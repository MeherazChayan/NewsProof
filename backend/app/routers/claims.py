from app.config import get_settings
import hashlib
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, HttpUrl, StrictBool
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api_helpers import job_to_response
from app.database import get_db
from app.models import ClaimFeedback, VerificationJob
from app.routers.verify import _enforce_rate_limit
from app.services.audit import append_audit_entry
from app.services.report import run
from app.services.verification import VerificationService

router = APIRouter(prefix="/results", tags=["claims"])


class Revision(BaseModel):
    text: str = Field(min_length=1, max_length=100000)
    context: str = Field(default="", max_length=5000)


class Contribution(BaseModel):
    participant: UUID
    vote: StrictBool | None = None
    comment: str | None = Field(None, max_length=3000)
    source: HttpUrl | None = None


def version(db, job_id):
    job = db.scalar(select(VerificationJob).where(VerificationJob.id == job_id).with_for_update())
    if not job or job.analysis_report.get("version") != "dis-1":
        raise HTTPException(404, "Claim report unavailable")
    return job


@router.post("/{job_id}/revisions")
def revise(job_id: UUID, body: Revision, request: Request, db: Session = Depends(get_db)):
    _enforce_rate_limit(request)
    parent = version(db, job_id)
    job = VerificationService(db)._create_job(parent.input_type, parent.input_value)
    job.parent_id = parent.id
    append_audit_entry(db, parent, "revision_created", {"child": str(job.id)})
    report = parent.analysis_report
    return job_to_response(run(db, job, body.text, body.context, report["metadata"],
        ["User correction. Provenance describes the original submission only."], original=report["provenance"], direct=report.get("direct_claim",False)))


@router.post("/{job_id}/claims/{index}/feedback")
def feedback(job_id: UUID, index: int, body: Contribution, request: Request, db: Session = Depends(get_db)):
    _enforce_rate_limit(request)
    job = version(db, job_id)
    if not 0 <= index < len(job.analysis_report["claims"]):
        raise HTTPException(404, "Claim unavailable")
    if body.vote is None and not (body.comment or body.source):
        raise HTTPException(422, "Provide feedback")
    participant = hashlib.sha256(body.participant.bytes).hexdigest()
    eligible = get_settings().participant_hashes
    if eligible and participant not in eligible:
        raise HTTPException(403, "An enrolled participant code is required")
    row = db.scalar(select(ClaimFeedback).filter_by(job_id=job_id, claim_index=index, participant=participant))
    if row is None:
        row = ClaimFeedback(job_id=job_id, claim_index=index, participant=participant)
        db.add(row)
    if body.vote is not None:
        if row.vote is not None:
            raise HTTPException(409, "Vote already recorded")
        row.vote = body.vote
    if body.comment:
        row.comment = body.comment
    if body.source:
        row.source = str(body.source)
    try:
        append_audit_entry(db, job, "claim_feedback", {"claim": index, "voted": body.vote is not None})
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(409, "Contribution already recorded") from exc
    db.refresh(job)
    return job_to_response(job)
