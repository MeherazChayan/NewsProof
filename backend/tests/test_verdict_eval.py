import csv
import json
import sys

import pytest
import verdict_eval as e


def row(i, label, text, article="", **more):
    return dict(record_id=f"r{i}", source_record_id=f"s{i}", source_split="train", source_label=label, content_type="Text",
                input_text=text, reference_claim=text, factcheck_reference_url=article or f"https://a.org/{i}", **more)


def test_split_removes_seen_duplicates_and_shared_articles():
    rows = [row(0, "Refuted", "The mayor closed nine city schools in June", "https://a.org/x"),
            row(1, "Refuted", "The mayor closed nine city schools in June."),
            row(2, "Refuted", "The mayor closed nine city schools in June 2020"),
            row(3, "Supported", "Rice exports doubled", "https://web.archive.org/web/2020/https://www.a.org/x?y=1"),
            row(4, "Supported", "Wheat imports fell sharply last winter")]
    chosen, dropped = e.split(rows, {"s0"}, 5, 1)
    assert [r["record_id"] for r in chosen] == ["r4"]
    assert dropped == {"seen source": 1, "duplicate": 1, "near duplicate": 1, "shared article": 1}


def test_blocked_pages():
    article = "https://web.archive.org/web/2021/https://www.paper.com/politics/story/"
    assert e.blocked("https://paper.com/politics/story?ref=1", article)
    assert not e.blocked("https://paper.com/other", article)
    assert e.blocked("https://www.snopes.com/a", "") and e.blocked("https://usatoday.com/news/factcheck/1", "")


def test_failures_count_against_accuracy():
    S, C, I, _ = e.LABELS
    m = e.measure([(S, S), (C, None), (C, I), (I, I)], {S: 1, C: 2, I: 1})
    assert (m["correct"], m["eligible"], m["accuracy"]) == (2, 4, .5)
    assert m["completed_accuracy"] == 2/3 and m["technical_failures"] == 1 and m["decisive"] == 1
    assert m["prevalence_weighted_accuracy"] == .5 and m["majority_baseline"]["correct"] == 2


def test_run_and_score_end_to_end(monkeypatch, tmp_path):
    claim = "The rate in 2020 was 20%."
    rows = [row(0, "Supported", claim), row(1, "Refuted", claim), row(2, e.AMBIGUOUS, claim)]
    for name in ("master.csv", "split.csv"):
        e.write_csv(tmp_path/name, rows, list(rows[0]))
    plan = dict(text=claim, english="", components=[claim], questions=["q"], anchors=[], support="s", challenge="c",
                en_support="", en_challenge="")
    bodies = [claim, "The rate in 2020 was 30%.", claim]
    with (tmp_path/"evidence.jsonl").open("w", encoding="utf8") as f:
        for r, b in zip(rows, bodies):
            print(json.dumps(dict(record_id=r["record_id"], plan=plan, error=None, leak_flags=[], sources=[
                dict(kind="page", url="https://x.org/a", title="", passage=b)])), file=f)

    def model(self, stage, task, data, schema, validate):
        body = data["passages"][0]["passage"]
        d = 1 if body == claim else -1
        return validate(dict(verdict="Supported" if d == 1 else "Contradicted", citations=[
            dict(source=0, component=0, direction=d, basis="direct", quote=body, reason="r")]))
    monkeypatch.setattr(e.context_v5.Session, "model", model)

    def broken(*a):
        raise ValueError("bad JSON")
    monkeypatch.setattr(e.context_v4.Session, "model", broken, raising=False)
    monkeypatch.setattr(e.context_v4.Session, "judge", broken)
    for stage in ("run", "run", "score"):
        monkeypatch.setattr(sys, "argv", ["x", stage, "--master", str(tmp_path/"master.csv"), "--out", str(tmp_path)])
        e.main()
    assert len(e.read_jsonl(tmp_path/"runs.jsonl")) == 6
    s = json.loads((tmp_path/"summary.json").read_text())
    assert s["arms"]["V5"]["correct"] == 2 and s["arms"]["V4"]["technical_failures"] == 2
    assert s["conflict_labels_awaiting_review_or_excluded"] == 1 and s["citations"]["accepted"] == 3
    assert len(list(csv.DictReader((tmp_path/"results.csv").open(encoding="utf-8-sig")))) == 3


def test_quota_stops_instead_of_recording_a_failure():
    session = e.context_v5.Session([])
    session.stopped.add("model")
    with pytest.raises(SystemExit):
        e.quota(session, ValueError("429"))
    session.stopped.clear()
    e.quota(session, ValueError("bad JSON"))


def test_cheapest_setting_must_stay_close_and_not_add_wrong_verdicts():
    def r(name, correct, wrong, usd):
        return dict(setting=name, correct=correct, wrong_decisive=wrong, usd=usd)
    rows = [r("opus", 20, 1, 1.0), r("sonnet", 19, 1, .5), r("haiku", 19, 4, .02), r("haiku-high", 15, 0, .03)]
    assert e.cheapest_good(rows)["setting"] == "sonnet"


def test_sweep_stops_at_the_cap_and_resumes(monkeypatch, tmp_path):
    claim = "A is B."
    rows = [row(i, "Supported", claim) for i in range(4)]
    for name in ("master.csv", "split.csv"):
        e.write_csv(tmp_path/name, rows, list(rows[0]))
    with (tmp_path/"evidence.jsonl").open("w", encoding="utf8") as f:
        for r in rows:
            print(json.dumps(dict(record_id=r["record_id"], error=None, plan={}, sources=[])), file=f)
    calls = []

    def fake(item, arm, kind):
        calls.append((item["record_id"], e.get_settings().claude_effort))
        return dict(record_id=item["record_id"], arm=arm, error=None, result=dict(label="Supported"), seconds=1,
                    usage=dict(input_tokens=0, output_tokens=50000))  # one dollar on Opus
    monkeypatch.setattr(e, "run_one", fake)
    for key in ("ASSESSMENT_URL", "ASSESSMENT_MODEL", "CLAUDE_EFFORT", "V3_MIN_INTERVAL"):
        monkeypatch.setenv(key, "1" if key == "V3_MIN_INTERVAL" else "low")
    base = ["x", "sweep", "--master", str(tmp_path/"master.csv"), "--out", str(tmp_path), "--workers", "1",
            "--settings", "claude-opus-5-6:high"]
    try:
        monkeypatch.setattr(sys, "argv", base + ["--max-usd", "2"])
        with pytest.raises(SystemExit):
            e.main()
        assert len(calls) == 2
        monkeypatch.setattr(sys, "argv", base + ["--max-usd", "9"])
        e.main()
        assert len(calls) == 4 and {c[1] for c in calls} == {"high"}
    finally:
        monkeypatch.undo()
        e.get_settings.cache_clear()


def test_gold_sources_leave_out_label_and_unanswered_questions():
    record = dict(label="Refuted", justification="Refuted because X", questions=[
        dict(question="Was it\nsold?", answers=[dict(answer="Yes", boolean_explanation="Sold in May.", answer_type="Boolean",
                                                     source_url="https://a.org")]),
        dict(question="Who?", answers=[dict(answer="No answer could be found.", answer_type="Unanswerable")])])
    found = e.gold_sources(record)
    assert [s["passage"] for s in found] == ["Was it sold?\nYes Sold in May."]
    assert "Refuted" not in json.dumps(found)


def test_main_score_and_coverage():
    S, C, I, _ = e.LABELS
    m = e.measure([(S, S), (S, C), (C, I), (C, C), (I, S), (I, I)])
    assert m["decisive_accuracy"] == .5 and m["coverage"] == .75
