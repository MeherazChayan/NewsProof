import pytest
from app.services import context_v4 as v
from app.services.decision import Evidence

TEXT = "The rate in 2020 was 20%."
PLAN = dict(components=[TEXT], questions=["What was the rate in 2020?"], text=TEXT,
            support="rate", challenge="correction", english="", en_support="", en_challenge="")


@pytest.mark.parametrize("body,quote,direction,judge,expected", [
    (TEXT, TEXT, 1, 1, "Supported"),
    ("The rate in 2020 was 30%.", "The rate in 2020 was 30%.", -1, -1, "Contradicted"),
    (TEXT, TEXT, 1, -1, "Insufficient Evidence"),
    ("No figures available.", TEXT, 1, 1, "Insufficient Evidence"),
    ("2021 saw 30%.", "2021 saw 30%.", -1, -1, "Insufficient Evidence"),
    ("2020 saw 30%.", "2020 saw 30%.", 1, 1, "Insufficient Evidence"),
    ("2020 saw 20.", "2020 saw 20.", 1, 1, "Insufficient Evidence"),
])
def test_binding(monkeypatch, body, quote, direction, judge, expected):
    session = v.Session([])
    source = dict(kind="reference", passage=TEXT+"\n"+body, url="https://example.org/a")
    def model(stage, task, data, schema, validate):
        return validate(dict(answers=[dict(source=0, question=0, component=0, answer=quote,
                                           quote=quote, direction=direction)]))
    def assess(plan, sources):
        assert "answers" not in sources[0]
        return [Evidence(url=source["url"], passage=source["passage"], origin="example",
                         direction=judge, establishes=[0], disproves=[0] if judge < 0 else [],
                         R=2,A=2,T=2,D=2,reasons={k:"ok" for k in ("R","A","T","D","direction")})], []
    monkeypatch.setattr(session,"model",model)
    monkeypatch.setattr(session,"judge",assess)
    result = session.compare(PLAN,reference=[source])["V4"]
    assert result["label"] == expected
    assert not result["queries"] and "answers" not in source


def test_hybrid_pool(monkeypatch):
    session = v.Session([])
    monkeypatch.setattr(session, "rerank", lambda p, pool: pool)
    rows = [dict(url="a",passage=t) for t in ("Other words", TEXT, "More data")]
    rows.append(dict(url="b",passage="Economic records"))
    result = session.select(rows, PLAN, 5)
    assert len(result) == 2 and TEXT in result[0]["passage"]


def test_bangla_numbers():
    q = "২০২০ সালে হার ছিল ২০ শতাংশ"
    answer = v.Answer(source=0,component=0,question=0,answer=q,quote=q,direction=1)
    assert not v.check_quote(TEXT,dict(kind="page",passage=q),answer)


def test_fact_check_filter():
    assert v.fact_check("https://www.snopes.com/article")
    assert not v.fact_check("https://snopes.com.example.com/")
