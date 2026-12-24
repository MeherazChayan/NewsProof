import json
from types import SimpleNamespace as N

import pytest
import verdict_eval as e
from app.config import get_settings
from app.services import claude_provider, context_v6 as v, researcher as r

PLAN = dict(text="The shop sold 500 kites in 2019.", components=["The shop sold 500 kites in 2019."], claim_date="2020-01-01")
PAGE = dict(url="https://a.org/x", title="Kites", published=None, author=None, publisher=None, retrieved_at="now",
            paragraphs=["Weather was fine all week in the town.", "The shop sold 500 kites in 2019, records show.", "Closing words here for now."])


def hit(url, title="Kites", **more):
    return dict(url=url, title=title, snippet="s", date="", site="", **more)


@pytest.fixture
def session(monkeypatch, tmp_path):
    cfg = get_settings().model_copy(update=dict(v3_cache=str(tmp_path), v3_min_interval=0, assessment_url=claude_provider.URL,
                                                assessment_model="claude-haiku-5-5", v3_retries=0, serper_api_key="k", v6_archive=False))
    return v.Session([], cfg)


def script(monkeypatch, *turns):
    """Each turn is a list of (tool, input). Records what the model was shown."""
    seen, left = [], list(turns)

    def turn(settings, system, tools, messages, usage, unavailable):
        seen.append(json.dumps(messages, default=str))
        calls = left.pop(0) if left else []
        return N(stop_reason="tool_use", content=[N(type="tool_use", id=str(i), name=n, input=a) for i, (n, a) in enumerate(calls)])
    monkeypatch.setattr(claude_provider, "turn", turn)
    return seen


def web(monkeypatch, results, pages=None):
    asked = []

    def search(self, query, site=None, limit=5, between=None, details=False):
        asked.append((query, site, between))
        return N(failure_reason=None, results=results(site) if callable(results) else results)
    monkeypatch.setattr(r.SerperSearchProvider, "search", search)
    monkeypatch.setattr(r, "fetch", lambda url: dict(PAGE, url=(pages or {}).get(url, url)))
    return asked


ASK = ("search", {"query": "kites", "from": "", "to": ""})


def go(session, searches=3, pages=2, permit=lambda url, text: True):
    return r.investigate(session, PLAN, searches, pages, permit)


def test_reads_and_returns_only_fetched_text(monkeypatch, session):
    web(monkeypatch, [hit("https://a.org/x")])
    seen = script(monkeypatch, [ASK], [("read", dict(result="R1", looking_for="500 kites"))], [("submit", dict(passages=["P2", "P99"]))])
    found, log = go(session)
    assert [f["passage"] for f in found] == [PAGE["paragraphs"][1]] and found[0]["kind"] == "page"
    assert "500 kites in 2019, records" in seen[-1] and log[-1] == {"read": "https://a.org/x"}


def test_limits_stop_the_loop(monkeypatch, session):
    asked = web(monkeypatch, [hit("https://a.org/x")])
    seen = script(monkeypatch, *[[ASK, ("search", {"query": f"k{i}", "from": "", "to": ""})] for i in range(40)])
    with pytest.raises(RuntimeError):
        go(session, searches=3)
    assert len(asked) <= 3 and len(seen) == r.TURNS and "Search limit reached" in seen[-1]


def test_blocked_and_redirected_pages_never_reach_the_model(monkeypatch, session):
    article = "https://checker.org/story"
    web(monkeypatch, [hit("https://www.snopes.com/kites", "Snopes on kites"), hit(article, "Source story"), hit("https://a.org/ok")],
        {"https://a.org/ok": "https://www.politifact.com/kites"})
    seen = script(monkeypatch, [ASK], [("read", dict(result="R1", looking_for="kites"))], [("submit", dict(passages=["P1"]))])
    found, _ = go(session, permit=lambda url, text: not e.off_limits(url, text, article))
    assert found == [] and "nopes" not in seen[-1] and "Source story" not in seen[-1] and "records show" not in seen[-1]


def test_other_fact_checks_allowed_but_never_the_source():
    article = "https://web.archive.org/web/2021/https://www.politifact.com/a/"
    assert not e.off_limits("https://www.snopes.com/a", "", article, True)
    assert e.off_limits("https://politifact.com/a", "", article, True) and e.off_limits("politifact.com", "Kites", article, True)
    assert e.off_limits("https://arxiv.org/abs/1", "", article, True)
    assert e.off_limits("https://www.wthr.com/article/verify-viral-image/1", "", article)
    assert e.off_limits("medium.com", "Fact check: kites", article) and e.off_limits("https://medium.com/pesa-check/a", "", article)


def test_redirect_link_is_found_on_its_own_site(monkeypatch, session):
    opaque = dict(hit(r.OPAQUE[0] + "?url=abc", "Kites sold ..."), site="https://a.org \u203a news")
    asked = web(monkeypatch, lambda site: [hit("https://a.org/x", "Kites sold out")] if site else [opaque])
    script(monkeypatch, [ASK], [("read", dict(result="R1", looking_for="500 kites"))], [("submit", dict(passages=["P2"]))])
    found, _ = go(session)
    assert found[0]["url"] == "https://a.org/x" and asked[1][:2] == ("Kites sold", "a.org")


def test_model_cannot_open_an_address_it_made_up(monkeypatch, session):
    web(monkeypatch, [hit("https://a.org/x")])
    seen = script(monkeypatch, [("read", dict(result="https://evil.org/?q=secret", looking_for=""))], [("submit", dict(passages=[]))])
    assert go(session)[0] == [] and "Unknown result number" in seen[-1]


def test_spent_search_quota_is_a_failure_not_a_finding(monkeypatch, session):
    monkeypatch.setattr(r.SerperSearchProvider, "search", lambda *a, **k: N(failure_reason="provider_limit_reached", results=[]))
    script(monkeypatch, [ASK])
    with pytest.raises(r.base.v2.Unavailable):
        go(session)


@pytest.mark.parametrize("after,expected", [(v.CONTRADICTED, v.INSUFFICIENT), (v.SUPPORTED, v.SUPPORTED), (v.INSUFFICIENT, v.INSUFFICIENT)])
def test_verdict_must_survive_the_opposite_search(monkeypatch, session, after, expected):
    page = dict(PAGE, kind="page", passage="x")
    monkeypatch.setattr(session, "research", lambda plan, s, p, ex, finding=None: (
        [dict(page, passage="against")] if finding else [page], []))
    labels = iter([v.SUPPORTED, after])
    monkeypatch.setattr(session, "assess", lambda plan, sources: dict(label=next(labels), S_plus=2, S_minus=2, unresolved=False))
    out = session.compare(dict(PLAN))["V6"]
    assert out["label"] == expected and out["label_before_challenge"] == v.SUPPORTED


def test_date_range_is_sent(monkeypatch):
    sent = {}

    def post(url, json, **k):
        sent.update(json)
        return N(status_code=200, raise_for_status=lambda: None, json=lambda: {"organic": [{"link": "https://a.org", "date": "Jan 2, 2020"}]})
    monkeypatch.setattr("app.services.search_providers.httpx.post", post)
    p = r.SerperSearchProvider(get_settings().model_copy(update=dict(serper_api_key="k")))
    out = p.search("q", between=(r.day("2020-01-01"), None), details=True)
    assert sent["tbs"] == "cdr:1,cd_min:01/01/2020,cd_max:" and out.results[0]["date"] == "Jan 2, 2020"
    sent.clear()
    assert "date" not in p.search("q").results[0] and "tbs" not in sent


def test_tables_and_pages_without_paragraph_markup_are_read():
    table = b"<title>T</title><p>This paragraph has more than enough words to be kept as a passage.</p><table><tr><th>County</th><th>Health share</th></tr><tr><td>Nairobi</td><td>24%</td></tr></table>"
    found = r.parse_page(table, "https://a.org")["paragraphs"]
    assert found[-1] == "County | Health share\nNairobi | 24%" and len(found) == 2
    pre = b"<pre>" + b"The Senate met at noon and was called to order by the presiding officer today.\n" * 4 + b"</pre>"
    assert "called to order" in r.parse_page(b"<html>" + pre.replace(b"noon", b"noon in Washington with several different members listening") + b"</html>", "https://a.org")["paragraphs"][0]
    with pytest.raises(ValueError):
        r.parse_page(b"<html><div>Loading</div></html>", "https://a.org")


def test_refusing_site_is_not_asked_again_and_costs_no_page(monkeypatch, session):
    web(monkeypatch, [hit("https://a.org/x"), hit("https://www.a.org/y"), hit("https://b.org/z")])
    opened = []

    def fetch(url):
        opened.append(url)
        if "a.org" in url:
            request = r.base.httpx.Request("GET", url)
            raise r.base.httpx.HTTPStatusError("no", request=request, response=r.base.httpx.Response(403, request=request))
        return dict(PAGE, url=url)
    monkeypatch.setattr(r, "fetch", fetch)
    look = dict(looking_for="500 kites")
    seen = script(monkeypatch, [ASK], [("read", dict(result="R1", **look))], [("read", dict(result="R2", **look))],
                  [("read", dict(result="R3", **look))], [("submit", dict(passages=["P2"]))])
    found, _ = go(session, pages=1)
    assert opened == ["https://a.org/x", "https://b.org/z"] and found[0]["url"] == "https://b.org/z"
    assert "refuses to be read" in seen[-1]


def refuse(url, code=403):
    request = r.base.httpx.Request("GET", url)
    raise r.base.httpx.HTTPStatusError("no", request=request, response=r.base.httpx.Response(code, request=request))


def archive(monkeypatch, session, saved=lambda url, near: dict(PAGE, url=r.ARCHIVE + "20200101id_/" + url, archived_at="20200101")):
    session.settings = session.settings.model_copy(update=dict(v6_archive=True))
    monkeypatch.setattr(r, "fetch", lambda url, timeout=7: refuse(url))
    monkeypatch.setattr(r, "archived", saved)


READ = [ASK], [("read", dict(result="R1", looking_for="500 kites"))], [("submit", dict(passages=["P2"]))]


def test_refused_page_is_read_from_the_archive_and_cited_as_such(monkeypatch, session):
    web(monkeypatch, [hit("https://a.org/x")])
    asked = []
    archive(monkeypatch, session, lambda url, near: asked.append((url, near)) or dict(PAGE, url=r.ARCHIVE + "2020id_/" + url))
    script(monkeypatch, *READ)
    found, _ = go(session)
    assert asked == [("https://a.org/x", "2020-01-01")] and found[0]["url"].startswith(r.ARCHIVE)


def test_archive_never_opens_a_blocked_page(monkeypatch, session):
    article = "https://checker.org/story"
    web(monkeypatch, [hit("https://a.org/x")])
    archive(monkeypatch, session, lambda url, near: dict(PAGE, url=r.ARCHIVE + "2020id_/" + article))
    seen = script(monkeypatch, *READ)
    with pytest.raises(RuntimeError):  # nothing could be read, so this is a failure and not a finding
        go(session, permit=lambda url, text: not e.off_limits(url, text, article))
    assert "records show" not in seen[-1]


def test_archive_that_refuses_is_left_alone(monkeypatch, session):
    web(monkeypatch, [hit("https://a.org/x"), hit("https://b.org/y")])
    asked = []
    archive(monkeypatch, session, lambda url, near: asked.append(url) or refuse(url, 429))
    script(monkeypatch, READ[0], READ[1], [("read", dict(result="R2", looking_for="kites"))], [("submit", dict(passages=[]))])
    with pytest.raises(RuntimeError):
        go(session)
    assert asked == ["https://a.org/x"]


def test_damaged_pdf_is_an_unreadable_page_not_a_crash():
    with pytest.raises(ValueError):
        r.parse_pdf(b"%PDF-1.4 broken", "https://a.org/x.pdf")
