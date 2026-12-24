import hashlib
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

from fastapi.encoders import jsonable_encoder
from starlette.concurrency import run_in_threadpool
from sqlalchemy import select

from app.config import get_settings
from app.models import ClaimFeedback, JobInputType, JobStatus, UploadedFile, VerificationJob
from app.services import contextual, provenance
from app.services.audit import append_audit_entry
from app.services.content_extraction import fetch_url_content
from app.services.decision import community
from app.services.context_v3 import Session as V3Session
from app.services.context_v4 import Session as V4Session
from app.services.context_v5 import Session as V5Session
from app.services.context_v6 import Session as V6Session
from app.services.media import extract_media_forensics, probe_media, sample_video_frames
from app.services.ocr import extract_text_details_from_image
from app.services.transcription_service import TranscriptionService

logger = logging.getLogger(__name__)
FAILED = "Unable to Assess"


def error(exc):
    logger.exception("Assessment operation failed")
    return str(exc) if isinstance(exc, contextual.Unavailable) else type(exc).__name__


def run(db, job, text, context="", metadata=None, limitations=None, failure=None, original=None, direct=False):
    settings = get_settings()
    usage, claims = [], []
    notes = list(limitations or [])
    normalized = "\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())
    architecture=settings.verification_architecture
    session_type = {"V4": V4Session, "V5": V5Session, "V6": V6Session}.get(architecture, V3Session)
    v3=session_type(usage,settings) if architecture!="V2" else None
    if not settings.assessment_url and not v3 and not direct:
        notes.append("Limited local claim extraction. Check for omitted assertions.")
    if not v3:
        notes.append("Evidence is limited to retrieved search passages. Review source context.")
    if not failure:
        try:
            if v3:
                extracted=v3.plans(text,context,direct) if normalized else []
            elif direct and normalized:
                extracted=[contextual.Claim(text=text,components=[text])]
            else:
                extracted=contextual.extract(normalized, context, usage) if normalized else []
            seen = set()
            for claim in extracted:
                details = claim if v3 else claim.model_dump()
                identity=(details["text"].strip(),details.get("start"))
                if identity in seen:
                    continue
                seen.add(identity)
                try:
                    exclude=job.input_value if job.input_type == JobInputType.url else None
                    result=v3.compare(claim,exclude)[architecture] if v3 else contextual.verify(claim,context,usage,exclude)
                except Exception as exc:
                    result = dict(label=None, status=FAILED, error=error(exc), evidence=[], S_plus=None, S_minus=None)
                claims.append({"status": "Assessed", **details, **result})
        except Exception as exc:
            failure = error(exc)
    if v3:
        notes.extend(dict.fromkeys(v3.notes))
    if failure:
        notes.append(failure)
    completed = sum(c["label"] is not None for c in claims)
    state = ("Partially assessed" if completed < len(claims) else "Assessed") if completed else (
        FAILED if failure or claims else "No Checkable Claim")
    job.content_preview = {"title": (metadata or {}).get("title") or (job.input_value or "")[:180], "text_excerpt": text[:500]}
    job.status = JobStatus.processed
    job.headline_message = f"{job.input_type.value.capitalize()} · {state}"
    job.short_reason = " · ".join(c["label"] or FAILED for c in claims) or state
    job.analysis_report = jsonable_encoder(dict(
        version="dis-1", architecture=architecture, direct_claim=direct, model=settings.assessment_model or "local-rules", usage=usage,
        parent_id=job.parent_id, submitted=job.input_value, text=text, context=context,
        status=state, claims=claims, metadata=metadata or {}, limitations=notes,
        language=(metadata or {}).get("detected_language") or ("bn" if re.search("[অ-৿]", text) else "en" if re.search("[a-zA-Z]", text) else "und"),
        provenance=original or provenance.findings(None), assessed_at=datetime.now(timezone.utc)))
    append_audit_entry(db, job, "claim_assessment", {"status": state, "parent": str(job.parent_id or ""),
                       "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                       "labels": [c["label"] for c in claims]})
    db.commit()
    db.refresh(job)
    return job


def submit_text(service, text, direct=False):
    job = service._create_job(JobInputType.text, text)
    digest = hashlib.sha256(text.encode()).hexdigest()
    return run(service.db, job, text, direct=direct, original=provenance.lookup(service.db, digest))


async def submit_url(service, url, fast):
    job = service._create_job(JobInputType.url, url)
    metadata, text, failure, digest = {}, "", None, None
    try:
        article = await fetch_url_content(url, fast_mode=fast)
        if article.original_bytes is not None:
            folder = Path(service.settings.upload_dir)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{job.id}.html").write_bytes(article.original_bytes)
            digest = hashlib.sha256(article.original_bytes).hexdigest()
        metadata = dict(title=article.title, author=article.author, published=article.publish_time,
                        canonical_url=article.canonical_url, publisher=article.metadata.get("publisher_name"),
                        http_status=article.metadata.get("fetch_status_code"),
                        extraction_method=article.metadata.get("extraction_method"),
                        keywords=article.metadata.get("keywords"), description=article.metadata.get("description"))
        if (article.metadata.get("fetch_limited") or article.metadata.get("source_type") == "url_fallback"
                or metadata["extraction_method"] == "metadata_title_description_fallback"
                or not article.main_text.strip()):
            failure = "Article unavailable"
        else:
            text = "\n".join(filter(None, [article.title, article.main_text]))
    except Exception as exc:
        failure = "URL extraction failed · " + error(exc)
    original = provenance.lookup(service.db, digest, url, metadata.get("title"))
    return await run_in_threadpool(run, service.db, job, text, metadata=metadata, failure=failure, original=original)


def process_media(service, job, paths, caption, speaker):
    kind = job.input_type.value
    notes, parts, assets = [], [], []
    metadata = {"caption": caption, "assets": assets, "claimed_speaker": speaker}
    recovered = False
    for path in paths:
        asset = {"sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}
        assets.append(asset)
        try:
            probe = probe_media(path) if kind != "image" else {}
            asset["metadata"] = extract_media_forensics(path, kind, probe)
            if kind != "audio":
                frames = [path] if kind == "image" else sample_video_frames(path, service.settings.upload_dir)
                if not frames:
                    notes.append("No video frames available")
                for frame in frames:
                    ocr = extract_text_details_from_image(frame)
                    if ocr["ocr_status"] in ("completed", "ocr_no_text_detected"):
                        recovered = True
                        parts.append(ocr["extracted_text"])
                    else:
                        notes.append(ocr["ocr_status"])
        except Exception as exc:
            notes.append(error(exc))
        if kind != "image":
            try:
                engine = TranscriptionService()
                speech = engine.transcribe_audio(path) if kind == "audio" else engine.transcribe_video_audio(path)
                metadata["detected_language"] = speech["detected_language"]
                metadata["speech_model"] = speech.get("model")
                if speech["transcript_status"] in ("completed", "speech_not_detected"):
                    recovered = True
                    parts.append(speech["transcript_text"])
                else:
                    notes.append(speech["transcript_status"])
            except Exception as exc:
                notes.append(error(exc))
    text = "\n".join(dict.fromkeys(filter(None, [caption, *parts])))
    if notes and text.strip():
        notes.append("Only recoverable material and supplied captions could be checked.")
    failure = None if text.strip() or recovered and not notes else "Media extraction failed"
    original = provenance.lookup(service.db, assets[0]["sha256"]) if len(assets) == 1 else provenance.findings(None)
    return run(service.db, job, text, speaker or "", metadata, notes, failure, original)


async def submit_media(service, kind, uploads, caption=None, speaker=None):
    for file in uploads:
        service._validate_upload(file, kind)
    job = service._create_job(kind, ", ".join(file.filename or "upload" for file in uploads))
    paths = []
    for index, file in enumerate(uploads):
        path = await service._store_upload(f"{job.id}-{index}", file, kind)
        paths.append(path)
        if not index:
            service.db.add(UploadedFile(job_id=job.id, original_filename=file.filename or "upload",
                stored_path=path, mime_type=file.content_type, file_size=Path(path).stat().st_size))
    append_audit_entry(service.db, job, "media_received", {"files": [Path(p).name for p in paths]})
    return await run_in_threadpool(process_media, service, job, paths, caption, speaker)


def with_feedback(db, job):
    report = job.analysis_report
    if not report.get("version") or db is None:
        return report
    entries = list(db.scalars(select(ClaimFeedback).where(ClaimFeedback.job_id == job.id)))
    claims = []
    for i, claim in enumerate(report["claims"]):
        rows = [row for row in entries if row.claim_index == i]
        claims.append({**claim, "community": community([row.vote for row in rows]),
                       "feedback": [dict(comment=r.comment, source=r.source) for r in rows if r.comment or r.source]})
    children = db.scalars(select(VerificationJob.id).where(VerificationJob.parent_id == job.id))
    return {**report, "claims": claims, "revisions": [str(child) for child in children]}
