import json

import pytest
from app.services import context_v6 as v

S, C, X, I = v.SUPPORTED, v.CONTRADICTED, v.CONFLICTING, v.INSUFFICIENT


def source(body, i=0, kind="page", published=None):
    return dict(kind=kind, passage=body, title="", published=published, url=f"https://s{i}.example.org/a")


def find(quotes, direction=1, component=0, basis="stated"):
    return dict(component=component, reason="r", basis=basis, direction=direction,
                quotes=[dict(source=i, quote=q) for i, q in quotes])


def run(monkeypatch, parts, sources, verdict, findings, relations=None, whole=None, **plan):
    session, stages = v.Session([]), []
    names = {1: "establishes", -1: "rules out", 0: "not settled"}

    def model(self, stage, task, data, schema, validate):
        stages.append(stage)
        if stage == "review":
            assert "direction" not in json.dumps(data) and "verdict" not in json.dumps(data)
            return validate(dict(items=[dict(id=i, reason="r", relation=names[r]) for i, r in enumerate(relations)],
                                 whole_reason="r", whole=whole))
        return validate(dict(verdict=verdict, findings=findings))
    monkeypatch.setattr(v.Session, "model", model)
    plan = dict(components=parts, questions=["q"], text=" ".join(parts), english="", **plan)
    return session.compare(plan, reference=sources)["V6"], stages


PHASES = "Phase 1 starts on 18 May and phase 2 on 8 June."


def test_several_quotes_settle_one_part_only_when_second_check_agrees(monkeypatch):
    pages = [source("Phase 1 begins on May 18."), source("Phase 2 begins on June 8.", 1)]
    both = [find([(0, "Phase 1 begins on May 18"), (1, "Phase 2 begins on June 8")], basis="combined")]
    r, _ = run(monkeypatch, [PHASES], pages, S, both, [1], "true")
    assert r["label"] == S and (r["S_plus"], r["S_minus"]) == (2, 0)
    r, _ = run(monkeypatch, [PHASES], pages, S, both, [0], "not settled")
    assert r["label"] == I


def test_invented_quote_never_counts(monkeypatch):
    r, stages = run(monkeypatch, ["The shop closed."], [source("The shop is open today.")], S, [find([(0, "The shop closed")])])
    assert r["label"] == I and stages == ["verdict"]
    assert r["findings"][0]["rejection"] == "Quote not found in passage"


@pytest.mark.parametrize("basis", ["silence", "allegation", "unreliable"])
def test_silence_and_rumor_never_contradict(monkeypatch, basis):
    r, stages = run(monkeypatch, ["Lemon cures flu."], [source("No study of lemon was found.")], C,
                    [find([(0, "No study of lemon was found")], -1, basis=basis)])
    assert r["label"] == I and stages == ["verdict"]


def test_story_traced_to_satire_contradicts(monkeypatch):
    page = [source("The story began on a satire website.")]
    quote = [(0, "The story began on a satire website")]
    r, _ = run(monkeypatch, ["Waters introduced the bill."], page, C, [find(quote, -1, basis="fabricated")], [-1], "false")
    assert r["label"] == C
    r, _ = run(monkeypatch, ["Waters introduced the bill."], page, S, [find(quote, 1, basis="fabricated")])
    assert r["label"] == I


def test_snippet_never_settles(monkeypatch):
    r, stages = run(monkeypatch, ["The shop closed."], [source("The shop closed.", kind="snippet")], S, [find([(0, "The shop closed")])])
    assert r["label"] == I and stages == ["verdict"] and r["S_plus"] == 1


def test_genuine_conflict_needs_two_pages(monkeypatch):
    a, b = "The mayor resigned on Monday.", "The mayor never resigned and still holds office."
    found = [find([(0, a)]), find([(1, b)], -1)]
    r, _ = run(monkeypatch, ["The mayor resigned."], [source(a), source(b, 1)], X, found, [1, -1], "not settled")
    assert r["label"] == X and (r["S_plus"], r["S_minus"]) == (2, 2)
    one = source(a + " " + b)
    r, _ = run(monkeypatch, ["The mayor resigned."], [one], X, [find([(0, a)]), find([(0, b)], -1)], [1, -1], "not settled")
    assert r["label"] == I


def test_question_words_are_not_evidence():
    s = source("Did the shop close?\nNo", kind="reference")
    assert v.locate(s, "Did the shop close") is None
    assert v.locate(s, "No") == (20, 22)


def test_late_pages_are_marked_not_dropped():
    assert v.late(source("x", published="2020-06-01"), "2020-01-01")
    assert not v.late(source("x", published="2020-01-20"), "2020-01-01") and not v.late(source("x"), "2020-01-01")


def test_unknown_part_is_an_error(monkeypatch):
    with pytest.raises(ValueError):
        run(monkeypatch, ["A closed."], [source("A closed.")], S, [find([(0, "A closed")], component=4)])


def test_long_plans_are_rejected(monkeypatch):
    monkeypatch.setattr(v.v5.Session, "model", lambda self, stage, task, data, schema, validate: validate(data))
    with pytest.raises(ValueError):
        v.Session([]).model("plan", "", dict(components=list("abcd"), anchors=[], questions=["q"]), {}, lambda r: r)
