"""Bounded public-page retrieval. Keep excerpts verbatim and use ranking only for selection."""
import ipaddress
import re
import socket
import unicodedata
from datetime import datetime, timezone
from urllib.parse import urljoin, urlsplit

import httpx
from bs4 import BeautifulSoup
from app.services.collective import similar


def now():
    return datetime.now(timezone.utc).isoformat()


def tokens(text):
    return {s for s in re.findall(r"[\w\u0980-\u09ff]+",unicodedata.normalize("NFC",text).casefold())
            if len(s)>1 and s not in {"in","an","of","to","is","was","on","the","by","that","for","and"}}


def fetch(url,readers=None,timeout=7):
    """readers holds (content type, parser, byte limit). The default reads HTML only."""
    readers=readers or (("html",parse_page,2500000),)
    # Pin the checked public address for each hop; preserve Host and TLS server name.
    for _ in range(4):
        u=httpx.URL(url)
        if u.scheme not in ("http","https") or u.port is not None or u.userinfo or not u.host:
            raise ValueError("Non-public URL")
        addresses=[ipaddress.ip_address(x[4][0]) for x in socket.getaddrinfo(
            u.host,443 if u.scheme=="https" else 80,type=socket.SOCK_STREAM)]
        if not addresses or any(not a.is_global or a.is_multicast for a in addresses):
            raise ValueError("Non-public address")
        address=min(addresses,key=lambda a:a.version)
        with httpx.Client(trust_env=False,timeout=timeout) as client, client.stream(
            "GET",u.copy_with(host=str(address)),headers={"Host":u.raw_host.decode(),"User-Agent":"NewsProof/3 research"},
            extensions={"sni_hostname":u.raw_host.decode()}) as res:
            if res.is_redirect:
                url=urljoin(url,res.headers["location"])
                continue
            res.raise_for_status()
            kind=res.headers.get("content-type","").lower()
            reader=next((r for r in readers if r[0] in kind),None)
            if not reader:
                raise ValueError("Non-HTML source")
            buf=bytearray()
            for chunk in res.iter_bytes(32768):
                buf.extend(chunk)
                if len(buf)>reader[2]:
                    raise ValueError("Page size limit")
        return reader[1](bytes(buf),url)
    raise ValueError("Redirect limit")


def paragraphs(node):
    paras=[" ".join(p.get_text(" ",strip=True).split()) for p in node.select("p,blockquote,li")]
    return [p for p in paras if len(p)>=40 and len(tokens(p))>=5]


def parse_page(content,url,choose=lambda soup:soup.article or soup.main or soup):
    soup=BeautifulSoup(content,"lxml")
    title=soup.title.get_text(" ",strip=True) if soup.title else ""
    def meta(key):
        node=soup.find("meta",attrs={"property":key}) or soup.find("meta",attrs={"name":key})
        return node.get("content") if node else None
    pub=meta("article:published_time") or meta("date")
    if not pub and soup.time:
        pub=soup.time.get("datetime")
    for node in soup.select("script,style,nav,footer,aside,form"):
        node.decompose()
    paras=paragraphs(choose(soup))
    if not paras:
        raise ValueError("No readable paragraphs")
    return dict(url=url,title=title,published=pub,author=meta("author"),publisher=meta("og:site_name"),
                retrieved_at=now(),paragraphs=paras[:300])


def rank(source, plan):
    words=tokens(source["passage"])
    coverage=max(len(words & tokens(t))/max(1,len(tokens(t))) for t in [plan["text"],plan["english"]])
    context=len(words & tokens(" ".join(plan["anchors"])))
    trace=int(source["kind"]!="snippet")+int(bool(source.get("published")))+int(bool(source.get("author")))
    host=urlsplit(source["url"]).hostname or ""
    basis=int(bool(re.search(r"\.(gov|edu|int)(\.|$)",host)))+int(bool(source.get("publisher")))
    facts=len(words & tokens(" ".join(plan["components"])))+int(bool(re.search(r"\d",source["passage"])))
    return (coverage,context,trace,basis,facts)


def select(sources,plan,limit):
    ranked=sorted(sources,key=lambda s:rank(s,plan),reverse=True)
    chosen=[]
    for s in ranked:
        if any(s["url"]==p["url"] or similar(s["passage"],p["passage"]) for p in chosen):
            continue
        chosen.append(s)
        if len(chosen)==limit:
            break
    return chosen


def find(session,queries,exclude=None,allowed=None):
    """Run the searches. Return usable hits by URL and the number of searches that worked."""
    hits={}
    successful=0
    for query in queries:
        try:
            data=session.search(query)
        except Exception as exc:
            session.note("search",exc)
            continue
        successful+=1
        for pos,r in enumerate(data["results"]):
            url=r["url"]
            if exclude and url.split("?")[0].rstrip("/")==exclude.split("?")[0].rstrip("/"):
                continue
            if allowed and not allowed(url):
                continue
            if url in hits:
                continue
            hits[url]=dict(kind="snippet",url=url,title=r["title"],passage=r["snippet"],
                           retrieved_at=data["at"],published=None,query=query,position=pos)
    if not successful:
        raise RuntimeError("All required queries failed")
    if successful<len(queries):
        session.notes.append("Partial search failure")
    return hits,successful


def retrieve(session,plan,queries,exclude=None,*,selector=None,allowed=None):
    hits,successful=find(session,queries,exclude,allowed)
    candidates=[]
    technical=0
    attempted=0
    # Interleave the query lists to give both directions and languages access to the page budget.
    for hit in sorted(hits.values(),key=lambda h:h["position"]):
        if not session.pages_left:
            break
        session.pages_left-=1
        attempted+=1
        try:
            page=session.cached("page",hit["url"],lambda:fetch(hit["url"]))
            if exclude and page["url"].split("?")[0].rstrip("/")==exclude.split("?")[0].rstrip("/"):
                continue
            if allowed and not allowed(page["url"]):
                continue
            paras=[{**{k:v for k,v in page.items() if k!="paragraphs"},"kind":"page",
                    "passage":p[:1000],"query":hit["query"],"discovered_url":hit["url"]}
                   for p in page["paragraphs"]]
            if selector:
                candidates.extend(paras)
            else:
                candidates.append(max(paras,key=lambda p:rank(p,plan)))
        except Exception as exc:
            if isinstance(exc,(OSError,httpx.TransportError)) or isinstance(exc,httpx.HTTPStatusError) and exc.response.status_code>=500:
                technical+=1
            session.note("page",exc)
    if hits and not candidates and attempted==technical:
        raise RuntimeError("No page retrieval capacity or all page requests failed technically")
    if not candidates and hits:
        session.notes.append("No readable primary pages. Search excerpts are partial only.")
        candidates=[h for h in hits.values() if h["passage"].strip()]
        if not candidates:
            raise RuntimeError("No readable evidence")
    if not candidates and successful<len(queries):
        raise RuntimeError("Incomplete retrieval without usable results")
    return (selector or select)(candidates,plan,session.settings.v3_passages)
