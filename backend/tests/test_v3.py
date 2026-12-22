from itertools import product
import pytest
from pydantic import ValidationError
from app.services import context_v3 as v, context_v4, retrieval_v3 as web, report
from app.services.collective import Chain, evaluate
from app.services.decision import Evidence, community
from app.models import JobInputType, ClaimFeedback
from app.services.verification import VerificationService
from app.config import get_settings


def passage(i, direction=1, q=2, ix=0, **changes):
    item=dict(passage=["A primary register documents this event","An independent investigation establishes the date",
                        "The published court decision explicitly rules it out"][i],url=f"https://s{i}.org/test",
              origin=f"origin-{i}",direction=direction,R=q,A=2,T=2,D=2,establishes=[ix],
              disproves=[ix] if direction==-1 else [],reasons={k:"fixture" for k in ("R","A","D","T","direction")})
    if q==1:
        item["D"]=1
    return Evidence(**{**item,**changes})


def compare(items,components=("a",),chains=(),option="V3-B",kind="page"):
    return evaluate(list(components),items,[dict(kind=kind,url=e.url,passage=e.passage) for e in items],chains,option)


U,Y,N,B="Insufficient Evidence","Supported","Contradicted","Conflicting Evidence"
@pytest.mark.parametrize("p,m,integrity,votes",list(product(range(3),range(3),
    ["Consistent","Inconsistent","Unavailable"],[[True],[True,False],[False],[]])))
def test_matrix(p,m,integrity,votes,db_session,monkeypatch):
    monkeypatch.setattr(v.Session,"judge",lambda *a:([passage(0,1,p),passage(1,-1,m)],[]))
    monkeypatch.setattr(v,"retrieve",lambda *a:[dict(kind="page",url=passage(i).url,passage=passage(i).passage) for i in range(2)])
    monkeypatch.setattr(v.Session,"plans",lambda *a:[dict(text="A is B.",components=["a"],support="a",challenge="b",en_support="",en_challenge="",english="",anchors=[],questions=["Is A B?"])])
    monkeypatch.setattr(context_v4, "retrieve", lambda *args, **kwargs: v.retrieve(*args))
    monkeypatch.setattr(context_v4.Session, "model", lambda *args: [
        context_v4.Answer(source=i, question=0, component=0, direction=d,
                          quote=passage(i).passage, answer="fixture")
        for i,d in enumerate((1,-1))])
    for option in ("V3-A","V3-B","V4"):
        monkeypatch.setattr(get_settings(),"verification_architecture",option)
        job=VerificationService(db_session)._create_job(JobInputType.text,"A is B.")
        report.run(db_session,job,"A is B.",original={"I":integrity})
        for i,vote in enumerate(votes):
            db_session.add(ClaimFeedback(job_id=job.id,claim_index=0,participant=str(i),vote=vote))
        db_session.flush()
        result=report.with_feedback(db_session,job)
        c=result["claims"][0]
        assert (c["S_plus"],c["S_minus"],c["label"])==(p,m,[[U,U,N],[U,U,N],[Y,Y,B]][p][m])
        assert result["provenance"]["I"]==integrity and c["community"]==community(votes)


def test_gate():
    assert compare([])["label"]==U
    assert compare([passage(0)],["a","b"])["S_plus"]==1
    assert compare([passage(0),passage(0)])["duplicates_removed"]==[1]
    assert compare([passage(0),passage(1,ix=1,origin="origin-0")],["a","b"])["label"]==U
    assert compare([passage(0,T=0)])["S_plus"]==0
    assert compare([passage(0,A=1)])["S_plus"]==1
    assert compare([passage(0)],kind="snippet")["S_plus"]==1
    assert compare([passage(0,-1)],["a","b"])["label"]==N
    assert compare([passage(0),passage(1,-1,T=0)])["label"]==Y
    chain=Chain(direction=1,component=1,members=[0,1],justification="The register identifies the event dated in the investigation.")
    items=[passage(0),passage(1,ix=1,D=1)]
    assert compare(items,["a","b"],[chain],"V3-A")["label"]==U
    assert compare(items,["a","b"])["label"]==U
    assert compare(items,["a","b"],[chain])["label"]==Y
    assert compare([passage(0,D=1),items[1]],["a","b"],[chain])["label"]==U
    assert compare([passage(0),passage(1,ix=1,T=1)],["a","b"],[chain])["label"]==U
    assert "Q" not in compare(items,["a","b"])["evidence"][0]
    with pytest.raises(ValueError):
        compare([passage(0,ix=2)])
    for value in [3,-1,1.1,True,"1"]:
        with pytest.raises(ValidationError):
            passage(0,A=value)


def test_plan_and_translation(monkeypatch,tmp_path):
    settings=get_settings().model_copy(update=dict(v3_cache=str(tmp_path),v3_min_interval=0))
    session=v.Session([],settings)
    text="ঢাকায় ২০২০ সালে ৫টি স্কুল বন্ধ হয়নি।"
    plan=dict(text="Changed",anchors=["ঢাকা"],components=[text],questions=["কয়টি স্কুল?"],
              support="ঢাকার স্কুল",challenge="ঢাকার স্কুল বন্ধ নয়",
              english="5 schools did not close in Dhaka in 2020.",en_support="Dhaka schools",en_challenge="Dhaka closures")
    checks={k:True for k in v.CHECK["required"]}
    checks["explanation"]="verified"
    def answer(task,*args):
        if task==v.TRANSLATE:
            return {"english":plan["english"],"question":plan["en_support"]}
        return plan if task==v.PLAN_TASK else checks
    monkeypatch.setattr(v.v2,"completion",answer)
    result=session.plans(text,direct=True)[0]
    assert result["text"]==text and result["english"]==plan["english"]
    assert not v.translation_ok({**plan,"english":"4 schools did not close in Dhaka in 2020."},checks)
    assert not v.translation_ok(plan,{**checks,"negation":False})
    assert session.plans(text,direct=True)[0]==result
    assert session.remaining["model"]==settings.v3_model_calls-3
    seen=[]
    monkeypatch.setattr(session,"search",lambda q:seen.append(q) or {"results":[]})
    assert session.compare(result)["V3-A"]["label"]==U
    assert result["support"] in seen and result["en_challenge"] in seen


def test_errors(monkeypatch,tmp_path):
    session=v.Session([],get_settings().model_copy(update=dict(v3_cache=str(tmp_path),v3_min_interval=0)))
    monkeypatch.setattr(session,"search",lambda q:1/0)
    with pytest.raises(RuntimeError):
        web.retrieve(session,{},["query"])
    monkeypatch.setattr(v.v2,"completion",lambda *a:{"spans":"invalid"})
    with pytest.raises(ValueError):
        session.plans("An assertion")
    assert session.remaining["model"]==session.settings.v3_model_calls-2
    with pytest.raises(ValueError):
        web.fetch("http://127.0.0.1/private")


def test_original_page():
    p=web.parse_page(b'<html><head><meta name="author" content="Writer"></head><body><article><p>This exact paragraph contains the evidence for the report.</p></article></body></html>',"https://example.org/")
    assert p["author"]=="Writer" and p["paragraphs"][0].startswith("This exact")


def test_direct_mode_and_workflow(client,monkeypatch):
    monkeypatch.setattr(get_settings(),"verification_architecture","V3-B")
    text="Dhaka did not record 25 cases in June 2020."
    def plans(session,raw,context,direct):
        assert raw==text and direct
        return [dict(text=raw,components=[raw])]
    monkeypatch.setattr(v.Session,"plans",plans)
    monkeypatch.setattr(v.Session,"compare",lambda *a:{"V3-B":compare([])})
    response=client.post("/api/v1/verify/text",json={"text":text,"direct_claim":True})
    r=response.json()["analysis_report"]
    assert r["direct_claim"] and r["claims"][0]["text"]==text and r["claims"][0]["label"]==U
    monkeypatch.setattr(v.Session,"compare",lambda *a:1/0)
    failed=client.post("/api/v1/verify/text",json={"text":text,"direct_claim":True}).json()["analysis_report"]
    assert failed["status"]=="Unable to Assess" and failed["claims"][0]["label"] is None


def test_bounds_and_provenance_of_passage(tmp_path,monkeypatch):
    settings=get_settings().model_copy(update=dict(v3_cache=str(tmp_path),v3_pages=1,v3_queries=1,v3_min_interval=0))
    session=v.Session([],settings)
    from app.services.search_providers import ProviderSearchResult
    url="https://example.org/record"
    monkeypatch.setattr(v.SerperSearchProvider,"search",lambda *a:ProviderSearchResult("serper",[dict(
        url=url,title="Record",snippet="Only an excerpt")],None))
    assert session.search("test")==session.search("test")
    with pytest.raises(v.v2.Unavailable):
        session.search("other query")
    monkeypatch.setattr(web,"fetch",lambda u:dict(url=u,title="Title",published="2020",retrieved_at="2026",
        paragraphs=["The published record states the location was Dhaka in 2020."]))
    items=web.retrieve(session,dict(text="Dhaka",english="",anchors=["Dhaka"],components=["Dhaka"]),["test"])
    assert items[0]["kind"]=="page" and items[0]["published"]=="2020" and "published record" in items[0]["passage"]
    assert session.pages_left==0


def test_v3_shares_evidence(monkeypatch):
    session=v.Session([])
    monkeypatch.setattr(v,"retrieve",lambda *a:[dict(kind="page",url=passage(0).url,passage=passage(0).passage)])
    calls=[]
    def judge(*args):
        calls.append(1)
        return [passage(0)],[]
    monkeypatch.setattr(session,"judge",judge)
    pair=session.compare(dict(text="Claim",components=["a"],support="a",challenge="b",en_support="",en_challenge="",english="",anchors=[],questions=[]))
    assert len(calls)==1 and pair["V3-A"]["evidence"][0]["passage"]==pair["V3-B"]["evidence"][0]["passage"]


def test_reference_isolation():
    from development import cases, SELECTION
    rows=list(cases())
    assert len(rows)==2*len(SELECTION)
    assert len(set(r["source_label"] for r in rows))==4
    assert [r["language"] for r in rows]==["en","bn-translated"]*len(SELECTION)


def test_grounding_excludes_unrelated_and_partial_components():
    plan=dict(text="Ada attended the festival and donated books",components=["Ada attended the festival","Ada donated books"])
    e=passage(0,establishes=[0,1])
    assert v.grounded(plan,dict(kind="page",passage="Ada attended the festival"),e).establishes==[0]
    assert v.grounded(plan,dict(kind="page",passage="The phone was slow"),e).direction==0
    assert v.grounded(plan,dict(kind="reference",passage="Did Ada donate books?\nUnknown"),e).direction==0
