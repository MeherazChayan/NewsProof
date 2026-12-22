from app.services import contextual, report
from app.services.search_providers import BraveSearchProvider, ProviderSearchResult


def test_rubric_bound_to_actual_source(monkeypatch):
    source = {"url":"https://example.org/story","snippet":"test passage"}
    monkeypatch.setattr(BraveSearchProvider,"search",
                        lambda *a: ProviderSearchResult("test",[source],None))
    rating = dict(direction=1,R=2,A=2,T=2,D=2,origin="test",establishes=[0],disproves=[],
                  reasons={k:"fixture" for k in ("direction","R","A","T","D")})
    monkeypatch.setattr(contextual,"completion",lambda *a: {"items":[rating]})
    result = contextual.verify(contextual.Claim(text="example",components=["example"]),"",[])
    assert result["label"] == "Supported"
    assert result["evidence"][0]["passage"] == source["snippet"]


def test_bilingual_extraction():
    claims = contextual.extract("Dhaka is a city and Paris is a capital. ঢাকায় বৃষ্টি হয়েছে।", "", [])
    assert len(claims) == 3


def test_video_frame_and_speech(client, monkeypatch):
    monkeypatch.setattr(report,"sample_video_frames",lambda *a:["frame"])
    monkeypatch.setattr(report,"extract_text_details_from_image",lambda *a:dict(ocr_status="completed",extracted_text="It is sunny."))
    monkeypatch.setattr(report.TranscriptionService,"transcribe_video_audio",lambda *a:
                        dict(detected_language="bn", transcript_text="আজ বৃষ্টি হয়েছে।",transcript_status="completed"))
    r = client.post("/api/v1/verify/video",files={"file":("test.mp4",b"fixture","video/mp4")}).json()["analysis_report"]
    assert r["language"] == "bn" and len(r["claims"]) == 2
    assert r["provenance"]["authenticity"] == "Authenticity Not Assessed"


def test_failed_ocr_and_supplied_claim(client, monkeypatch):
    monkeypatch.setattr(report,"extract_text_details_from_image",lambda *a:dict(ocr_status="ocr_error"))
    files = {"file":("test.jpg",b"fixture","image/jpeg")}
    r = client.post("/api/v1/verify/image",files=files).json()["analysis_report"]
    assert r["status"] == "Unable to Assess"
    r = client.post("/api/v1/verify/image",files=files,data={"caption_or_claim":"It is sunny."}).json()["analysis_report"]
    assert r["claims"][0]["text"] == "It is sunny."
    assert "ocr_error" in r["limitations"]
