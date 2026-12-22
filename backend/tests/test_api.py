from app.services.content_extraction import ExtractedPayload


def test_verify_text_and_history(client):
    response = client.post("/api/v1/verify/text", json={"text": "This is a long enough body of text for verification."})
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "Processed"
    assert len(payload["audit_trail"]) >= 1
    assert "analysis_report" in payload
    assert payload["input_type"] == "text"
    assert payload["analysis_report"]["version"] == "dis-1"
    assert payload["analysis_report"]["provenance"]["sha256"]

    history = client.get("/api/v1/history")
    assert history.status_code == 200
    assert len(history.json()["items"]) == 1


def test_publishers_crud(client):
    create_payload = {
        "name": "Metro Wire",
        "domain": "metro.test",
        "metadata": {"country": "US"},
        "public_keys": [{"key_id": "k1", "algorithm": "Ed25519", "public_key": "abc", "is_active": True}],
    }
    create_response = client.post("/api/v1/publishers", json=create_payload)
    assert create_response.status_code == 200
    publisher_id = create_response.json()["id"]

    list_response = client.get("/api/v1/publishers")
    assert list_response.status_code == 200
    assert len(list_response.json()) == 1

    update_response = client.put(
        f"/api/v1/publishers/{publisher_id}",
        json={**create_payload, "name": "Metro Wire Updated"},
    )
    assert update_response.status_code == 200
    assert update_response.json()["name"] == "Metro Wire Updated"

    delete_response = client.delete(f"/api/v1/publishers/{publisher_id}")
    assert delete_response.status_code == 200


def test_content_records_crud(client):
    publisher_response = client.post(
        "/api/v1/publishers",
        json={
            "name": "Wire Desk",
            "domain": "wiredesk.test",
            "metadata": {"domains": ["www.wiredesk.test"], "names": ["Wire Desk"]},
            "public_keys": [{"key_id": "k1", "algorithm": "Ed25519", "public_key": "abc", "is_active": True}],
        },
    )
    publisher_id = publisher_response.json()["id"]

    create_response = client.post(
        "/api/v1/content-records",
        json={
            "publisher_id": publisher_id,
            "canonical_url": "https://www.wiredesk.test/story",
            "title": "Wire Desk Story",
            "author": "Reporter",
            "publish_time": "2026-03-17T10:30:00",
            "normalized_text": "wire desk story body",
            "content_hash": "hash123",
            "signature": None,
            "key_id": None,
            "source_metadata": {},
        },
    )
    assert create_response.status_code == 200
    record_id = create_response.json()["id"]

    list_response = client.get(f"/api/v1/content-records?publisher_id={publisher_id}")
    assert list_response.status_code == 200
    assert len(list_response.json()) == 1

    update_response = client.put(
        f"/api/v1/content-records/{record_id}",
        json={
            "canonical_url": "https://www.wiredesk.test/story",
            "title": "Wire Desk Story Updated",
            "author": "Reporter",
            "publish_time": "2026-03-17T10:30:00",
            "normalized_text": "wire desk story body",
            "content_hash": "hash123",
            "signature": None,
            "key_id": None,
            "source_metadata": {},
        },
    )
    assert update_response.status_code == 200
    assert update_response.json()["title"] == "Wire Desk Story Updated"

    delete_response = client.delete(f"/api/v1/content-records/{record_id}")
    assert delete_response.status_code == 200


def test_url_verification_happy_path(client, monkeypatch):
    async def fake_fetch(_url: str, fast_mode=False):
        return ExtractedPayload(
            title="Trusted article",
            author="Reporter",
            publish_time=None,
            canonical_url="https://example.com/story",
            main_text="Trusted article body",
            hero_image_url=None,
            normalized_text="trusted article body",
            content_hash="abc123",
            metadata={},
        )

    monkeypatch.setattr("app.services.report.fetch_url_content", fake_fetch)
    response = client.post("/api/v1/verify/url", json={"url": "https://example.com/story"})
    assert response.status_code == 200
    assert response.json()["analysis_report"]["metadata"]["author"] == "Reporter"


def test_legacy_consensus_rejected_on_claim_report(client):
    verify_response = client.post("/api/v1/verify/text", json={"text": "This is a long enough body of text for verification."})
    job_id = verify_response.json()["job_id"]

    vote_response = client.post(
        f"/api/v1/consensus/{job_id}/votes",
        json={
            "reporter_name": "Analyst",
            "role": "fact_checker",
            "vote_value": -1,
            "confidence": 0.8,
            "report_reason": "The source looks altered compared with the original publication.",
            "evidence_url": "https://example.com/evidence"
        },
    )
    assert vote_response.status_code == 409


def test_text_feedback_submission_and_summary(client):
    verify_response = client.post("/api/v1/verify/text", json={"text": "This is a long enough body of text for verification."})
    assert verify_response.status_code == 200
    job_id = verify_response.json()["job_id"]

    url = f"/api/v1/results/{job_id}"
    feedback_response = client.post(url+"/claims/0/feedback", json={
        "participant":"11111111-1111-4111-a111-111111111111",
        "comment":"Consider the official press release.",
        "source":"https://example.com/press-release"})
    assert feedback_response.status_code == 200
    claim = client.get(url).json()["analysis_report"]["claims"][0]
    assert claim["feedback"][0]["source"] == "https://example.com/press-release"
    assert claim["community"]["count"] == 0


def test_explicit_text_revision(client):
    first = client.post("/api/v1/verify/text", json={"text":"Dhaka is a city."}).json()
    second = client.post("/api/v1/results/"+first["job_id"]+"/revisions", json={"text":"Dhaka is a capital."}).json()
    assert second["analysis_report"]["parent_id"] == first["job_id"]
    assert second["analysis_report"]["submitted"] == "Dhaka is a city."


def test_claim_votes_do_not_transfer_across_versions(client, monkeypatch):
    async def fake_fetch(_url: str, fast_mode=False):
        return ExtractedPayload(
            title="CNN article",
            author="Hanako Montgomery",
            publish_time=None,
            canonical_url="https://www.cnn.com/2026/03/19/world/example-story",
            main_text="The story was published yesterday.",
            hero_image_url=None,
            normalized_text="The story was published yesterday.",
            content_hash="cnn-same-link-hash",
            metadata={"publisher_name": "CNN", "source_domain": "www.cnn.com"},
        )

    monkeypatch.setattr("app.services.report.fetch_url_content", fake_fetch)

    first = client.post("/api/v1/verify/url", json={"url": "https://www.cnn.com/2026/03/19/world/example-story"})
    assert first.status_code == 200
    first_job_id = first.json()["job_id"]

    vote_response = client.post(
        f"/api/v1/results/{first_job_id}/claims/0/feedback",
        json={"participant":"11111111-1111-4111-a111-111111111111","vote":True},
    )
    assert vote_response.status_code == 200

    second = client.post("/api/v1/verify/url", json={"url": "https://www.cnn.com/2026/03/19/world/example-story"})
    assert second.status_code == 200
    second_job_id = second.json()["job_id"]

    summary_response = client.get(f"/api/v1/results/{second_job_id}")
    assert summary_response.status_code == 200
    assert summary_response.json()["analysis_report"]["claims"][0]["community"]["count"] == 0


def test_verify_audio_upload(client):
    response = client.post(
        "/api/v1/verify/audio",
        files={"file": ("sample.wav", b"fake-wave-data", "audio/wav")},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["analysis_report"]["status"] == "Unable to Assess"
    assert payload["analysis_report"]["provenance"]["sha256"]


def test_verify_video_upload(client):
    response = client.post(
        "/api/v1/verify/video",
        files={"file": ("sample.mp4", b"fake-video-data", "video/mp4")},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["analysis_report"]["status"] == "Unable to Assess"
    assert payload["analysis_report"]["provenance"]["sha256"]


def test_video_upload_uses_video_size_limit(client):
    response = client.post(
        "/api/v1/verify/video",
        files={"file": ("large.mp4", b"x" * 6_000_000, "video/mp4")},
    )
    assert response.status_code == 200
