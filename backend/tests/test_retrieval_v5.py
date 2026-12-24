import httpx
import pytest
from app.config import get_settings
from app.services import context_v4, context_v5, retrieval_v3 as v3, retrieval_v5 as w

LONG = "The published register states that the rate in Dhaka reached twenty percent."
PLAN = dict(text="The rate was 217 in Dhaka.", english="", anchors=["Dhaka"], components=["The rate was 217 in Dhaka."],
            questions=["What was the rate?"], support="rate Dhaka", challenge="rate Dhaka false", en_support="", en_challenge="")


def html(body):
    return ("<html><head><title>T</title></head><body>" + body + "</body></html>").encode()


def test_reader_finds_the_real_article():
    card, story = "<article><h3>More</h3></article>", "<article>" + f"<p>{LONG}</p>" * 3 + "</article>"
    assert len(w.parse_page(html(card + story), "u")["paragraphs"]) == 3
    outside = card + "".join(f"<div><p>{LONG} {i}</p></div>" for i in range(4))
    assert len(w.parse_page(html(outside), "u")["paragraphs"]) == 4
    with pytest.raises(ValueError):
        v3.parse_page(html(card + story), "u")  # V3 and V4 keep their behaviour


def pdf(text):
    stream = b"BT /F1 12 Tf 20 700 Td (" + text.encode() + b") Tj ET"
    parts = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
             b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 900 800]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
             b"<</Length %d>>stream\n%s\nendstream" % (len(stream), stream), b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
    out, at = b"%PDF-1.4\n", []
    for i, p in enumerate(parts, 1):
        at.append(len(out))
        out += b"%d 0 obj%s endobj\n" % (i, p)
    xref = len(out)
    out += b"xref\n0 6\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % a for a in at)
    return out + b"trailer<</Size 6/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % xref


def test_pdf_text_and_scans():
    assert w.parse_pdf(pdf(LONG), "u")["paragraphs"] == [LONG]
    with pytest.raises(ValueError, match="No readable"):
        w.parse_pdf(pdf(""), "u")


def web(monkeypatch, pages):
    """Serve pages over a fake transport through the real address checks."""
    def handle(request):
        reply = pages[request.headers["host"]]
        return reply if isinstance(reply, httpx.Response) else httpx.Response(200, headers={"content-type": reply[0]}, content=reply[1])
    real = httpx.Client
    monkeypatch.setattr(v3.httpx, "Client", lambda **k: real(transport=httpx.MockTransport(handle)))
    monkeypatch.setattr(v3.socket, "getaddrinfo", lambda host, *a, **k: [
        (0, 0, 0, "", ("127.0.0.1" if host.startswith("private") else "93.184.216.34", 443))])


def test_fetch_types_limits_and_private_redirects(monkeypatch):
    web(monkeypatch, {"a.org": ("application/pdf", pdf(LONG)), "big.org": ("text/html", b"x" * 2_600_000),
                      "bigpdf.org": ("application/pdf", b"x" * 8_100_000),
                      "hop.org": httpx.Response(302, headers={"location": "https://private.org/"})})
    assert w.fetch("https://a.org/f.pdf")["paragraphs"] == [LONG]
    with pytest.raises(ValueError, match="Non-HTML"):
        v3.fetch("https://a.org/f.pdf")
    for host in ("big.org", "bigpdf.org"):
        with pytest.raises(ValueError, match="size"):
            w.fetch(f"https://{host}/")
    with pytest.raises(ValueError, match="Non-public"):
        w.fetch("https://hop.org/")


def session(monkeypatch, tmp_path, results, pages, kind=context_v5.Session, **changes):
    settings = get_settings().model_copy(update=dict(v3_cache=str(tmp_path), v3_min_interval=0, v3_followup=False, **changes))
    s = kind([], settings)
    monkeypatch.setattr(s, "search", lambda q: dict(at="now", results=[dict(url=u, title="", snippet=t) for u, t in results]))
    opened = []

    def fetch(url, *a):
        opened.append(url)
        page = pages.get(url, LONG + " " + url)
        if isinstance(page, Exception):
            raise page
        body = page if isinstance(page, dict) else dict(url=url, paragraphs=[page])
        return dict(dict(title="", published=None, author=None, publisher=None, retrieved_at="now"), **body)
    monkeypatch.setattr(w, "fetch", fetch)
    monkeypatch.setattr(v3, "fetch", fetch)
    return s, opened


def test_social_pages_are_not_opened_but_excerpts_remain(monkeypatch, tmp_path):
    s, opened = session(monkeypatch, tmp_path, [("https://www.facebook.com/p", "Dhaka rate excerpt"), ("https://a.org/", "x")],
                        {"https://a.org/": ValueError("No readable paragraphs")})
    found = s.retrieve(PLAN, ["q"])
    assert opened == ["https://a.org/"] and "facebook" in found[0]["url"] + found[-1]["url"]
    assert {f["kind"] for f in found} == {"snippet"} and any("social media" in n for n in s.notes)


def test_failures_do_not_use_the_page_budget_and_attempts_stop(monkeypatch, tmp_path):
    results = [(f"https://s{i}.org/", "x") for i in range(30)]
    bad = {u: ValueError("No readable paragraphs") for u, _ in results[:5]}
    s, opened = session(monkeypatch, tmp_path, results, bad)
    assert s.retrieve(PLAN, ["q"]) and len(opened) == 13 and s.pages_left == 0
    s, opened = session(monkeypatch, tmp_path / "b", results, {u: ValueError("No readable paragraphs") for u, _ in results})
    assert s.retrieve(PLAN, ["q"])[0]["kind"] == "snippet" and len(opened) == 16


def test_result_with_the_claims_figures_is_opened_first(monkeypatch, tmp_path):
    s, opened = session(monkeypatch, tmp_path, [("https://a.org/", "Weather in Dhaka"), ("https://b.org/", "rate of 217 in Dhaka")],
                        {}, v3_pages=1)
    s.retrieve(PLAN, ["q"])
    assert opened == ["https://b.org/"]


def test_redirect_to_excluded_or_disallowed_page_is_dropped(monkeypatch, tmp_path):
    moved = {"https://a.org/": dict(url="https://own.org/story?x=1", paragraphs=[LONG]),
             "https://b.org/": dict(url="https://snopes.com/x", paragraphs=[LONG])}
    s, _ = session(monkeypatch, tmp_path, [(u, "x") for u in [*moved, "https://c.org/"]], moved)
    found = s.retrieve(PLAN, ["q"], "https://own.org/story", allowed=lambda u: "snopes" not in u)
    assert [f["url"] for f in found] == ["https://c.org/"]


def test_all_technical_failures_are_reported(monkeypatch, tmp_path):
    s, _ = session(monkeypatch, tmp_path, [("https://a.org/", "x")], {"https://a.org/": httpx.ConnectError("down")})
    with pytest.raises(RuntimeError, match="technically"):
        s.retrieve(PLAN, ["q"])


def test_v4_still_uses_its_own_reader(monkeypatch, tmp_path):
    results = [("https://www.facebook.com/p", "x"), ("https://a.org/", "rate of 217 in Dhaka")]
    s, opened = session(monkeypatch, tmp_path, results, {}, kind=context_v4.Session)
    s.retrieve(PLAN, ["q"])
    assert opened == [u for u, _ in results]


def test_spent_ranking_quota_does_not_stop_the_verdict_model(monkeypatch, tmp_path):
    settings = get_settings().model_copy(update=dict(v3_cache=str(tmp_path), cohere_api_key="k", v5_rerank_interval=0))

    def post(url, **kw):
        return httpx.Response(429, request=httpx.Request("POST", url))
    monkeypatch.setattr(context_v4.httpx, "post", post)
    for kind, stopped in ((context_v5.Session, {"rerank"}), (context_v4.Session, {"model"})):
        s = kind([], settings)
        pool = [dict(passage=LONG)]
        assert s.rerank(PLAN, pool) == pool and s.stopped == stopped
