from sqlalchemy import select
from app.config import get_settings
from app.models import ContentRecord
from app.security import verify_ed25519_signature


def findings(digest, record=None, trusted=False, title=None):
    result = dict(P="Unknown", S="Unavailable", H_hash="Unavailable", M="Unknown",
                  I="Unavailable", sha256=digest, authenticity="Authenticity Not Assessed")
    if not digest or not record or not record.publisher:
        return result
    key = next((k for k in record.publisher.public_keys if k.key_id == record.key_id
                and k.is_active and k.algorithm.lower() == "ed25519"), None)
    valid = False
    if key and record.signature:
        try:
            valid = verify_ed25519_signature(key.public_key, record.signature, digest.encode())
        except ValueError:
            valid = False
        result["S"] = "Valid" if valid else "Invalid"
        if valid and trusted and digest == record.content_hash:
            result.update(P="Established", publisher=record.publisher.name)
    if trusted:
        matches = digest == record.content_hash
        result["H_hash"] = "Match" if matches else "Mismatch"
        if record.title and title:
            result["M"] = "Consistent" if title.strip() == record.title.strip() else "Inconsistent"
        if result["S"] != "Unavailable":
            result["I"] = "Consistent" if matches and valid else "Inconsistent"
    return result


def lookup(db, digest, url=None, title=None):
    if not digest:
        return findings(None)
    condition = ContentRecord.canonical_url == url if url else ContentRecord.content_hash == digest
    records = db.scalars(select(ContentRecord).where(condition).order_by(ContentRecord.id.desc()))
    # Only operator-pinned immutable snapshots are trust anchors. Public registry writes alone never confer trust.
    pins = get_settings().trusted_records
    fallback = None
    for record in records:
        if not record.publisher:
            continue
        fallback = fallback or record
        key = next((k.public_key for k in record.publisher.public_keys if k.key_id == record.key_id and k.is_active), None)
        snapshot = dict(publisher=record.publisher.name, key=key, digest=record.content_hash,
                        url=record.canonical_url, title=record.title)
        if pins.get(str(record.id)) == snapshot:
            return findings(digest, record, True, title)
    return findings(digest, fallback)
