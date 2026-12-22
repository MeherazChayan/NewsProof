import httpx
from evaluate import evaluate, summarize, AMBIGUOUS


def test_reference_is_never_submitted(tmp_path):
    row = dict(content_type="URL", record_id="r",source_record_id="s", input_url="https://example.org/",
               reference_claim="A reference claim",source_label="Refuted",factcheck_reference_url="secret")
    def handler(request):
        assert request.content == b'{"url":"https://example.org/"}'
        claim = dict(text="Different claim",label="Supported",S_plus=2,S_minus=0,evidence=[])
        return httpx.Response(200,json=dict(job_id="a",analysis_report=dict(claims=[claim],version="test",
            usage=[],metadata={},limitations=[],status="Assessed",model="fixture")))
    with httpx.Client(transport=httpx.MockTransport(handler),base_url="http://localhost") as client:
        result = evaluate(client,row,tmp_path,{})
    assert result["status"] == "alignment_required" and result["predicted"] is None


def test_grouped_metrics():
    row = dict(record_id="a",source_record_id="1",content_type="Text",expected="Supported",
               predicted="Contradicted",status="classified",seconds=1)
    rows = [row,dict(row,record_id="b",content_type="URL",predicted="Supported"),
            dict(row,record_id="c",source_record_id="2",expected=None,source_label=AMBIGUOUS,
                 predicted="Insufficient Evidence"),
            dict(row,record_id="d",source_record_id="3",predicted=None,status="inaccessible")]
    stats = summarize(rows)
    assert stats["overall"]["records"] == 3
    assert stats["overall"]["four"]["accuracy"] == 0
    assert stats["overall"]["four"]["coverage"] == .5
    assert stats["overall"]["three"]["accuracy"] == .5
    assert stats["modalities"]["URL"]["four"]["accuracy"] == 1
    assert stats["workflow"]["completion_rate"] == .75
