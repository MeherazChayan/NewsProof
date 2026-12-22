import httpx
import pytest

from app.config import get_settings
from app.services import contextual
from app.services.search_providers import SerperSearchProvider, select_provider
from app.services.search_service import SearchService


@pytest.fixture
def serper(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "serper_api_key", "test-only")
    return select_provider(settings)


def test_serper_query(serper, monkeypatch):
    def post(url, **kw):
        assert url == "https://google.serper.dev/search"
        assert kw["headers"]["X-API-KEY"] == "test-only"
        assert kw["json"] == {"q": "site:example.org ঢাকা", "num": 5}
        assert not kw["follow_redirects"]
        item = {"link":"https://example.org/story", "snippet":"ঢাকা", "title":"Title"}
        return httpx.Response(200, request=httpx.Request("POST",url),
                              json={"organic":[{"link":"javascript:test"},item,item]})
    monkeypatch.setattr(httpx,"post",post)
    result = SearchService().search_with_debug("ঢাকা",expected_domain="example.org")
    assert result["provider_status"] == {"serper":"configured"}
    assert [r.snippet for r in result["results"]] == ["ঢাকা"]


@pytest.mark.parametrize("status,payload,reason",[
    (401, {}, "provider_auth_failed"),
    (429, {}, "provider_limit_reached"),
    (200, {}, "invalid_response"),
    (200, {"organic":[{}]}, "invalid_response"),
    (200, {"organic":[]}, "no_results"),
])
def test_serper_claim_status(serper,monkeypatch,status,payload,reason):
    monkeypatch.setattr(httpx,"post",lambda url,**kw: httpx.Response(
        status, request=httpx.Request("POST",url),json=payload))
    claim = contextual.Claim(text="A is B",components=["A is B"])
    usage = []
    if reason == "no_results":
        assert contextual.verify(claim,"",usage)["label"] == "Insufficient Evidence"
    else:
        with pytest.raises(contextual.Unavailable,match=reason):
            contextual.verify(claim,"",usage)
    assert usage == [dict(provider="serper",configured=True,failure=reason,hits=0)]


def test_no_key_and_provider_order(monkeypatch):
    settings = get_settings()
    assert SerperSearchProvider(settings).search("example").failure_reason == "provider_not_configured"
    monkeypatch.setattr(settings,"serper_api_key","test")
    assert select_provider(settings).provider_name == "serper"
    monkeypatch.setattr(settings,"brave_search_api_key","test")
    assert select_provider(settings).provider_name == "brave"
