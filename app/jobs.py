"""Try-on job processing. Used inline (BackgroundTasks) in dev and by worker.py
as a separate scalable process in production."""
import json
import logging
import uuid
from datetime import datetime, timezone

from sqlalchemy import update

from .db import SessionLocal
from .engine import get_engine
from .models import JobStatus, TryOnJob
from .storage import abs_path
from .config import get_settings

log = logging.getLogger("tryon.jobs")


def claim_job(db, job_id: int) -> bool:
    """Atomically move queued -> processing so only one worker takes a job."""
    res = db.execute(
        update(TryOnJob)
        .where(TryOnJob.id == job_id, TryOnJob.status == JobStatus.queued)
        .values(status=JobStatus.processing)
    )
    db.commit()
    return res.rowcount == 1


def process_job(job_id: int) -> None:
    db = SessionLocal()
    try:
        if not claim_job(db, job_id):
            return
        job = db.get(TryOnJob, job_id)
        try:
            from .deps import has_permission

            hq = has_permission(job.user, "tryon:hq")
            adjust = json.loads(job.params) if job.params else {}
            g = job.garment
            bits = [b for b in (getattr(g, "color", ""), getattr(g, "fabric", ""), g.name or g.category) if b]
            adjust = {**adjust, "description": " ".join(bits)[:90]}   # short, like the Space expects: "olive cotton Round Neck T-shirt"
            img = get_engine().run(
                str(abs_path(job.person_path)),
                str(abs_path(job.garment.image_path)),
                job.garment.category,
                hq=hq,
                adjust=adjust,
            )
            note = img.info.get("fallback")
            if note:
                job.error = f"AI engine failed, basic overlay shown instead: {note}"
            rel = f"results/{uuid.uuid4().hex}.jpg"
            img.save(get_settings().storage_dir / rel, "JPEG", quality=92 if hq else 85)
            job.result_path = rel
            job.status = JobStatus.done
        except Exception as e:  # noqa: BLE001
            log.exception("job %s failed", job_id)
            job.status = JobStatus.failed
            job.error = str(e)[:500]
        job.finished_at = datetime.now(timezone.utc)
        db.commit()
    finally:
        db.close()


def poll_once() -> int:
    """Process all queued jobs once (used by worker.py). Returns count."""
    db = SessionLocal()
    try:
        ids = [r[0] for r in db.query(TryOnJob.id).filter(TryOnJob.status == JobStatus.queued)
               .order_by(TryOnJob.id).limit(20)]
    finally:
        db.close()
    for i in ids:
        process_job(i)
    return len(ids)
