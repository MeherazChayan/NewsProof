"""V5 page reading. V3 supplies search, address checks and page cleaning."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from urllib.parse import urlsplit

import httpx
from pypdf import PdfReader

from app.services import grounding, retrieval_v3 as v3

# These return a sign-in shell without the post. Their search excerpts are still kept.
UNREADABLE = ("facebook.com", "instagram.com", "youtube.com", "youtu.be", "tiktok.com", "x.com", "twitter.com", "reddit.com")
TOGETHER = 4


def unreadable(url):
    host = (urlsplit(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in UNREADABLE)


def main_block(soup):
    """The fullest article or main block, or the whole page if that holds less than half its text."""
    everything = len(v3.paragraphs(soup))
    blocks = [(len(v3.paragraphs(b)), b) for b in soup.select("article,main")]
    count, block = max(blocks, key=lambda b: b[0], default=(0, soup))
    return block if count and 2 * count >= everything else soup


def parse_page(content, url):
    return v3.parse_page(content, url, main_block)


def parse_pdf(content, url):
    reader = PdfReader(BytesIO(content))
    found = []
    for page in reader.pages[:40]:
        text = ""
        # PDF text has a line break per printed line, so rebuild passages from sentence ends.
        for line in [*(page.extract_text() or "").splitlines(), ""]:
            text = " ".join([*text.split(), *line.split()])
            if not line.strip() or len(text) >= 400 and text[-1] in ".!?\u0964" or len(text) >= 900:
                found.append(text)
                text = ""
    found = [p for p in found if len(p) >= 40 and len(v3.tokens(p)) >= 5]
    if not found:
        raise ValueError("No readable paragraphs")
    info = reader.metadata or {}
    return dict(url=url, title=str(info.get("/Title") or ""), published=None, author=str(info.get("/Author") or "") or None,
                publisher=None, retrieved_at=v3.now(), paragraphs=found[:300])


def fetch(url):
    return v3.fetch(url, (("html", parse_page, 2_500_000), ("application/pdf", parse_pdf, 8_000_000)))


def order(hits, plan):
    """Open results that share the claim's words and figures first, then by search position."""
    claim = plan["text"] + " " + (plan.get("english") or "")
    words, figures = v3.tokens(claim), grounding.values(claim)

    def score(hit):
        text = hit["title"] + " " + hit["passage"]
        shared = len(words & v3.tokens(text)) / max(1, len(words))
        return shared + (len(figures & grounding.values(text)) / len(figures) if figures else 0)
    return sorted(hits, key=lambda h: (-round(score(h), 3), h["position"]))


def same(a, b):
    return a.split("?")[0].rstrip("/") == b.split("?")[0].rstrip("/")


def retrieve(session, plan, queries, exclude=None, *, selector=None, allowed=None):
    if not session.pages_left:
        raise RuntimeError("No page retrieval capacity")
    hits, successful = v3.find(session, queries, exclude, allowed)
    queue = [h for h in order(hits.values(), plan) if not unreadable(h["url"])]
    if len(queue) < len(hits):
        session.notes.append(f"{len(hits) - len(queue)} social media results not opened")
    # Leave attempts for a follow-up search, which has its own share of the page budget.
    left = min(session.attempts_left, 2 * session.pages_left)
    candidates, tried, technical = [], 0, 0

    def read(hit):
        try:
            return session.cached("page5", hit["url"], lambda: fetch(hit["url"]))
        except Exception as exc:
            return exc
    with ThreadPoolExecutor(TOGETHER) as pool:
        while queue and left and session.pages_left:
            size = min(TOGETHER, left, session.pages_left)
            group, queue = queue[:size], queue[size:]
            left -= len(group)
            tried += len(group)
            session.attempts_left -= len(group)
            for hit, page in zip(group, pool.map(read, group)):
                if isinstance(page, Exception):
                    technical += (isinstance(page, (OSError, httpx.TransportError)) or
                                  isinstance(page, httpx.HTTPStatusError) and page.response.status_code >= 500)
                    session.note("page", page)
                    continue
                if exclude and same(page["url"], exclude) or allowed and not allowed(page["url"]):
                    continue
                session.pages_left -= 1
                rows = [{**{k: v for k, v in page.items() if k != "paragraphs"}, "kind": "page", "passage": p[:1000],
                         "query": hit["query"], "discovered_url": hit["url"]} for p in page["paragraphs"]]
                candidates.extend(rows if selector else [max(rows, key=lambda r: v3.rank(r, plan))])
    if tried and tried == technical:
        raise RuntimeError("All page requests failed technically")
    if not candidates and hits:
        session.notes.append("No readable primary pages. Search excerpts are partial only.")
        candidates = [h for h in hits.values() if h["passage"].strip()]
        if not candidates:
            raise RuntimeError("No readable evidence")
    if not candidates and successful < len(queries):
        raise RuntimeError("Incomplete retrieval without usable results")
    return (selector or v3.select)(candidates, plan, session.settings.v3_passages)
