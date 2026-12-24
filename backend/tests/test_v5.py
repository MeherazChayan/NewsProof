import json

import httpx
import pytest
from app.config import get_settings
from app.services import context_v5 as v, contextual, grounding as g

RATE = "The rate in 2020 was 20%."
WORDS = {1: "establishes", -1: "rules out", 0: "does not say"}


# --- spans -------------------------------------------------------------------
@pytest.mark.parametrize("body,quote", [
    ("It began on the 20 th of March 2020 nationwide.", "It began on the 20th of March 2020 nationwide."),
    ("He didn’t resign from office.", "He didn't resign from office"),
    ("The rate was\u00a05% then.", "the rate was 5% then."),
    ("Talks ran 2019–2020 in Dhaka.", "Talks ran 2019-2020 in Dhaka."),
    ("Caf\u00e9 owners agreed to it.", "Cafe\u0301 owners agreed to it."),
    ("স্কুল বন্ধ হয়\u200cনি।", "স্কুল বন্ধ হয়নি"),
])
def test_harmless_differences_resolve_to_original_text(body, quote):
    start, end = g.locate(body, quote)
    assert g.plain(body[start:end]) == g.plain(quote)


@pytest.mark.parametrize("body,quote", [
    ("The rate was 20.5% then.", "The rate was 20"),        # cuts a number
    ("There were 1,200 cases.", "There were 1"),
    ("It is unlawful to vote twice.", "lawful to vote twice"),  # cuts a word
    ("He was nowhere near it.", "He was now here near it."),
    ("He did not resign.", "He did resign."),
    ("First part.\n[…]\nSecond part.", "First part. […] Second part."),
    ("Anything", "  "),
])
def test_changed_meaning_does_not_resolve(body, quote):
    assert g.locate(body, quote) is None


def test_repeated_text_uses_whole_word_match():
    assert g.locate("Unlawful acts. lawful acts.", "lawful acts") == (15, 26)


# --- quantities --------------------------------------------------------------
@pytest.mark.parametrize("component,text,missing", [
    ("5 schools closed.", "Five schools closed.", False),
    ("It cost $2 million.", "It cost $2,000,000 in all.", False),
    ("It cost 20 lakh taka.", "It cost 2 million taka.", False),
    ("The rate was 5%.", "The rate was 5 per cent.", False),
    ("The rate was 5%.", "হার ছিল ৫ শতাংশ", False),
    ("The rate was 5%.", "The rate rose 5 percentage points.", True),
    ("The rate was 5%.", "The rate was 5.", True),
    ("It cost $2 million.", "It cost $2 billion.", True),
    ("It opened in March 2020.", "It opened in May 2020.", True),
    ("It opened in March 2020.", "It opened on 2020-03-11.", False),
    ("It may have 5 rooms.", "It has 5 rooms.", False),
])
def test_quantities_in_context(component, text, missing):
    assert bool(g.missing_values(component, text)) is missing


# --- verdict path ------------------------------------------------------------
def source(body, i=0, kind="page", title=""):
    return dict(kind=kind, passage=body, title=title, url=f"https://s{i}.example.org/a")


def cite(quote, direction, src=0, component=0, basis="direct"):
    return dict(source=src, component=component, direction=direction, basis=basis, quote=quote, reason="r")


def run(monkeypatch, components, sources, verdict, citations, review=None):
    plan = dict(components=components, questions=["q?"], text=" ".join(components), english="",
                support="s", challenge="c", en_support="", en_challenge="")
    session = v.Session([])
    stages = []

    def model(stage, task, data, schema, validate):
        stages.append(stage)
        if stage == "review":
            assert "direction" not in json.dumps(data)
            assert review is not None, "unexpected second call"
            return validate(dict(items=[dict(id=i, relation=WORDS[r], reason="r") for i, r in enumerate(review)]))
        return validate(dict(verdict=verdict, citations=citations))
    monkeypatch.setattr(session, "model", model)
    result = session.compare(plan, reference=sources)["V5"]
    return result, stages


def test_supported_and_contradicted_use_one_call(monkeypatch):
    r, stages = run(monkeypatch, [RATE], [source(RATE)], "Supported", [cite(RATE, 1)])
    assert r["label"] == "Supported" and stages == ["verdict"]
    body = "The rate in 2020 was 30%."
    r, stages = run(monkeypatch, [RATE], [source(body)], "Contradicted", [cite(body, -1)])
    assert r["label"] == "Contradicted" and stages == ["verdict"]
    a = r["evidence"][0]["answers"][0]
    assert body[a["start"]:a["end"]] == a["quote"] and not a["rejection"]


def test_every_component_needed_for_support_one_for_refutation(monkeypatch):
    parts = ["Rahim won the race.", "Rahim is a doctor."]
    r, _ = run(monkeypatch, parts, [source(parts[0])], "Supported", [cite(parts[0], 1)], review=[1])
    assert r["label"] == "Insufficient Evidence" and r["missing_support"] == [parts[1]]
    no = "Rahim is not a doctor."
    r, _ = run(monkeypatch, parts, [source(no)], "Contradicted", [cite(no, -1, component=1)])
    assert r["label"] == "Contradicted"


@pytest.mark.parametrize("change,label", [
    (dict(kind="snippet"), "Insufficient Evidence"),
    (dict(basis="allegation"), "Insufficient Evidence"),
    (dict(basis="silence"), "Insufficient Evidence"),
])
def test_weak_evidence_never_settles(monkeypatch, change, label):
    kind, basis = change.get("kind", "page"), change.get("basis", "direct")
    r, _ = run(monkeypatch, [RATE], [source(RATE, kind=kind)], "Supported", [cite(RATE, 1, basis=basis)], review=[1])
    assert r["label"] == label and r["S_plus"] == 1


@pytest.mark.parametrize("relation,label", [(1, "Supported"), (0, "Insufficient Evidence"), (-1, "Insufficient Evidence")])
def test_inference_settles_only_when_the_second_check_agrees(monkeypatch, relation, label):
    r, stages = run(monkeypatch, [RATE], [source(RATE)], "Supported", [cite(RATE, 1, basis="inference")], review=[relation])
    assert r["label"] == label and stages == ["verdict", "review"]
    # The model itself saw too little evidence, so nothing is promoted and no second call is made.
    r, stages = run(monkeypatch, [RATE], [source(RATE)], "Insufficient Evidence", [cite(RATE, 1, basis="inference")])
    assert r["label"] == "Insufficient Evidence" and stages == ["verdict"]
    r, stages = run(monkeypatch, [RATE], [source(RATE, kind="snippet")], "Supported", [cite(RATE, 1, basis="inference")])
    assert r["label"] == "Insufficient Evidence" and stages == ["verdict"]


def test_no_evidence_is_insufficient_not_failure(monkeypatch):
    r, stages = run(monkeypatch, [RATE], [source("Unrelated cooking advice.")], "Insufficient Evidence", [])
    assert r["label"] == "Insufficient Evidence" and stages == ["verdict"]


def test_different_reference_year_goes_to_review(monkeypatch):
    body = "The rate for 2021 was 30%."
    r, stages = run(monkeypatch, [RATE], [source(body)], "Contradicted", [cite(body, -1)])
    assert r["label"] == "Insufficient Evidence" and stages == ["verdict"]
    assert r["evidence"][0]["answers"][0]["rejection"] == "Figure for another period"
    claim, body = "He won 5 seats in 2020.", "He won 7 seats."
    r, stages = run(monkeypatch, [claim], [source(body)], "Contradicted", [cite(body, -1)], review=[0])
    assert r["label"] == "Insufficient Evidence" and stages == ["verdict", "review"]
    claim, body = "The law passed in 2019.", "The law passed in May 2021."
    r, _ = run(monkeypatch, [claim], [source(body)], "Contradicted", [cite(body, -1)], review=[-1])
    assert r["label"] == "Contradicted"


def test_polarity_mismatch_goes_to_review(monkeypatch):
    claim, body = "He resigned from office.", "He resigned from office was not a claim we could confirm."
    r, stages = run(monkeypatch, [claim], [source(body)], "Supported", [cite("He resigned from office", 1)], review=[0])
    assert r["label"] == "Insufficient Evidence" and "review" in stages


def test_genuine_conflict_needs_distinct_sources(monkeypatch):
    no = "The rate in 2020 was 30%, the auditor found."
    r, _ = run(monkeypatch, [RATE], [source(RATE), source(no, 1)], "Conflicting Evidence",
               [cite(RATE, 1), cite(no, -1, src=1)], review=[1, -1])
    assert r["label"] == "Conflicting Evidence"
    both = RATE + " " + no
    r, _ = run(monkeypatch, [RATE], [source(both)], "Conflicting Evidence",
               [cite(RATE, 1), cite(no, -1)], review=[1, -1])
    assert r["label"] == "Insufficient Evidence"


def test_bad_citations_are_dropped_with_reasons(monkeypatch):
    r, _ = run(monkeypatch, [RATE], [source(RATE)], "Supported",
               [cite("invented text", 1), cite(RATE, 1, src=9), cite(RATE, 1, component=4), cite(RATE, 1)])
    assert r["label"] == "Supported"
    assert sum(bool(a["rejection"]) for a in r["evidence"][0]["answers"]) == 1
    assert len(r["invalid_citations"]) == 2
    r, _ = run(monkeypatch, [RATE], [source("The rate in 2020 was 20.")], "Supported",
               [cite("The rate in 2020 was 20.", 1)])
    assert r["label"] == "Insufficient Evidence"
    assert "Missing" in r["evidence"][0]["answers"][0]["rejection"]


def test_reference_question_is_not_evidence(monkeypatch):
    r, _ = run(monkeypatch, [RATE], [source(RATE + "\nNo figures available.", kind="reference")],
               "Supported", [cite(RATE, 1)])
    assert r["label"] == "Insufficient Evidence"


# --- model failures ----------------------------------------------------------
def cohere(monkeypatch, replies, tmp_path):
    sent = []

    def post(url, **kw):
        sent.append(kw["json"])
        text, reason = replies[min(len(sent) - 1, len(replies) - 1)]
        return httpx.Response(200, request=httpx.Request("POST", url), json=dict(
            finish_reason=reason, message=dict(content=[dict(text=text)])))
    settings = get_settings().model_copy(update=dict(
        assessment_url="https://api.cohere.com/v2/chat", assessment_model="m", assessment_key="k",
        v3_cache=str(tmp_path), v3_min_interval=0))
    monkeypatch.setattr(contextual, "get_settings", lambda: settings)
    monkeypatch.setattr(contextual.httpx, "post", post)
    return v.Session([], settings), sent


GOOD = json.dumps(dict(verdict="Insufficient Evidence", citations=[]))
PLAN = dict(components=[RATE], questions=["q?"], text=RATE, english="")


@pytest.mark.parametrize("bad", [('{"verdict": "Supp', "COMPLETE"), (GOOD, "MAX_TOKENS"), ("[]", "COMPLETE"),
                                 ('{"verdict":"Maybe","citations":[]}', "COMPLETE")])
def test_bad_output_retried_once_with_feedback_and_not_cached(monkeypatch, tmp_path, bad):
    session, sent = cohere(monkeypatch, [bad, (GOOD, "COMPLETE")], tmp_path)
    assert session.assess(PLAN, [source(RATE)])["label"] == "Insufficient Evidence"
    assert len(sent) == 2 and sent[0]["messages"] != sent[1]["messages"]
    session, sent = cohere(monkeypatch, [bad], tmp_path / "b")
    with pytest.raises(Exception):
        session.assess(PLAN, [source(RATE)])
    assert len(sent) == 2 and not list((tmp_path / "b").rglob("*.json"))


def test_report_separates_failure_from_insufficient(monkeypatch, db_session):
    from app.models import JobInputType
    from app.services import report
    from app.services.verification import VerificationService
    settings = get_settings()
    monkeypatch.setattr(settings, "verification_architecture", "V5")
    plan = dict(PLAN, support="s", challenge="c", en_support="", en_challenge="")
    monkeypatch.setattr(v.Session, "plans", lambda *a: [plan])
    monkeypatch.setattr(v.Session, "retrieve", lambda *a, **k: [source("Unrelated cooking advice.")])

    def broken(*a):
        raise ValueError("Incomplete model response MAX_TOKENS")
    for model, label, status in ((lambda s, stage, *a: a[-1](json.loads(GOOD)), "Insufficient Evidence", "Assessed"),
                                 (broken, None, "Unable to Assess")):
        monkeypatch.setattr(v.Session, "model", model)
        job = VerificationService(db_session)._create_job(JobInputType.text, RATE)
        claim = report.run(db_session, job, RATE).analysis_report["claims"][0]
        assert (claim["label"], claim["status"]) == (label, status)


@pytest.mark.parametrize("text,expected", [
    ("He did not go.", True), ("সে যায়নি।", True), ("এটি সত্য নয়", True), ("It isn’t so.", True),
    ("Notably he left.", False), ("সে নিয়ে গেছে", False),
])
def test_negation(text, expected):
    assert g.negated(text) is expected


def test_approximate_figure_goes_to_review(monkeypatch):
    claim, body = "52% of people live in cities.", "Nearly 1 in 2 people live in cities."
    r, stages = run(monkeypatch, [claim], [source(body)], "Contradicted", [cite(body, -1)], review=[0])
    assert r["label"] == "Insufficient Evidence" and stages == ["verdict", "review"]
    assert not g.approximate("The rate was 30%.") and g.approximate("প্রায় ৫০ জন")


def test_neutral_citation_does_not_fail_the_claim(monkeypatch):
    r, stages = run(monkeypatch, [RATE], [source(RATE)], "Supported", [cite(RATE, 0), cite(RATE, 1)])
    assert r["label"] == "Supported" and stages == ["verdict"]


def test_evidence_published_after_the_claim_is_not_used():
    from datetime import date
    rows = [dict(published=p) for p in ("2019-05-01T10:00:00Z", "2019-05-25", "2026-08-26", None, "last week", "2018")]
    assert [r["published"] for r in v.in_time(rows, date(2019, 5, 7))] == ["2019-05-01T10:00:00Z", "2019-05-25", None, "last week", "2018"]


def test_claim_date_reaches_the_model_and_late_pages_do_not(monkeypatch):
    s = v.Session([])
    seen = []

    def model(stage, task, data, schema, validate):
        seen.append((task, data))
        return validate(json.loads(GOOD))
    monkeypatch.setattr(s, "model", model)
    late = dict(source("Late report.", 1), published="2026-08-26")
    s.assess(dict(PLAN, claim_date="2019-06-22"), [source(RATE), late])
    task, data = seen[0]
    assert "claim_date" in task and data["claim_date"] == "2019-06-22" and len(data["passages"]) == 1
    assert any("published after" in n for n in s.notes)
    assert s.assess(dict(PLAN, claim_date="2019-06-22"), [late])["label"] == "Insufficient Evidence" and len(seen) == 1
    s.assess(PLAN, [source(RATE), late])
    assert "claim_date" not in seen[1][0] + str(seen[1][1]) and len(seen[1][1]["passages"]) == 2
