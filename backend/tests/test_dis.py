from itertools import product
from types import SimpleNamespace
import hashlib
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from app.security import encode_public_key, encode_private_key, sign_ed25519_message
from app.services import contextual, report
from app.services.decision import Evidence, assess, community, sufficiency
from app.services.provenance import findings
from app.services.search_providers import BraveSearchProvider, ProviderSearchResult
from app.models import JobInputType
from app.services.verification import VerificationService

U, Y, N, B = "Insufficient Evidence", "Supported", "Contradicted", "Conflicting Evidence"
MATRIX = [[U,U,N], [U,U,N], [Y,Y,B]]


def item(d, q, indices=(0,), **changes):
    return Evidence(**{**dict(direction=d, R=q, A=2, T=2, D=2, reasons={}, passage="test fixture",
        origin="same", url="https://example.org", establishes=list(indices),
        disproves=list(indices) if d == -1 else []), **changes})


@pytest.mark.parametrize("plus,minus,integrity,votes", list(product(range(3), range(3),
    ["Consistent", "Inconsistent", "Unavailable"], [[True], [True, False], [False], []])))
def test_independence(db_session, monkeypatch, plus, minus, integrity, votes):
    monkeypatch.setattr(contextual, "verify", lambda *args: assess(["fact"], [item(1, plus), item(-1, minus)]))
    job = VerificationService(db_session)._create_job(JobInputType.text, "A is B")
    report.run(db_session, job, "The city is in Bangladesh.", original={"I":integrity})
    for i, vote in enumerate(votes):
        db_session.add(report.ClaimFeedback(job_id=job.id, claim_index=0, participant=str(i), vote=vote))
    db_session.flush()
    result = report.with_feedback(db_session, job)
    claim = result["claims"][0]
    assert result["provenance"]["I"] == integrity
    assert claim["community"]["count"] == len(votes)
    assert (claim["S_plus"], claim["S_minus"], claim["label"]) == (plus, minus, MATRIX[plus][minus])


def test_sufficiency():
    for key in "RATD":
        assert item(1, 2, **{key:0}).Q == 0
    assert assess(["a"], [])["label"] == U
    assert sufficiency([item(1,2)]*4, {0,1}, 1) == 1
    result = assess(["a","b"], [item(1,2), item(1,2,[1]), item(-1,2,disproves=[])])
    assert result["label"] == Y and result["S_minus"] == 1
    assert assess(["a","b"], [item(-1,2)])["label"] == N
    assert assess(["a"], [item(-1,2,T=0), item(0,2)])["S_minus"] == 0
    assert community([True, False, None]) == {"count":2,"agreement":50}
    assert community([])["agreement"] is None


def test_reference():
    key = Ed25519PrivateKey.generate()
    digest = hashlib.sha256(b"submitted").hexdigest()
    public = SimpleNamespace(public_key=encode_public_key(key.public_key()), key_id="test", is_active=True, algorithm="Ed25519")
    record = SimpleNamespace(publisher=SimpleNamespace(public_keys=[public],name="test"), key_id="test",
        content_hash=digest, signature=sign_ed25519_message(encode_private_key(key),digest.encode()), title=None)
    assert findings(digest,record)["P"] == "Unknown"
    assert findings(digest,record)["H_hash"] == "Unavailable"
    assert findings(digest,record,True)["P"] == "Established"
    assert findings(digest,record,True)["H_hash"] == "Match"
    changed = findings(hashlib.sha256(b"edited").hexdigest(),record,True)
    assert changed["S"] == "Invalid" and changed["H_hash"] == "Mismatch"


def test_workflow(client, monkeypatch):
    def submit(text):
        return client.post("/api/v1/verify/text", json={"text":text}).json()
    assert submit("What do you think?")["analysis_report"]["status"] == "No Checkable Claim"
    monkeypatch.setattr(BraveSearchProvider,"search",lambda *a: ProviderSearchResult("test",[],"timeout"))
    assert submit("Dhaka is a city.")["analysis_report"]["status"] == report.FAILED
    monkeypatch.setattr(BraveSearchProvider,"search",lambda *a: ProviderSearchResult("test",[],"no_results"))
    response = submit("Dhaka is a city. Paris is in France.")
    url = "/api/v1/results/" + response["job_id"]
    path = url + "/claims/0/feedback"
    body = {"participant":"10101010-aaaa-4444-bbbb-123456789012", "vote":False,"source":"https://example.org"}
    assert client.post(path,json=body).status_code == 200
    assert client.post(path,json=body).status_code == 409
    a,b = client.get(url).json()["analysis_report"]["claims"]
    assert a["label"] == U and a["community"]["agreement"] == 0 and b["community"]["count"] == 0
    child = client.post(url+"/revisions",json={"text":"Dhaka is in Bangladesh."}).json()
    assert child["analysis_report"]["parent_id"] == response["job_id"]
    assert child["analysis_report"]["claims"][0]["community"]["count"] == 0
    assert client.get(url).json()["analysis_report"]["text"] == response["analysis_report"]["text"]
    monkeypatch.setattr(contextual,"extract",lambda *a: 1/0)
    assert submit("Dhaka is a city.")["analysis_report"]["status"] == report.FAILED
