import json
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import func
from sqlalchemy.orm import Session

from .. import storage
from ..audit import log_action
from ..config import get_settings
from ..db import get_db
from ..deps import has_permission, require
from ..jobs import process_job
from ..models import Garment, JobStatus, TryOnJob, User
from ..schemas import JobOut

router = APIRouter(prefix="/api/tryon", tags=["tryon"])


def _quota(user: User) -> int:
    return getattr(get_settings(), f"quota_{user.role.value}")


def _used_today(db: Session, user: User) -> int:
    start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    return db.query(func.count(TryOnJob.id)).filter(
        TryOnJob.user_id == user.id, TryOnJob.created_at >= start).scalar() or 0


def _out(j: TryOnJob) -> JobOut:
    o = JobOut.model_validate(j)
    if j.status == JobStatus.done:
        o.result_url = f"/api/tryon/jobs/{j.id}/result"
    return o


def _owned_or_admin(db: Session, jid: int, user: User) -> TryOnJob:
    j = db.get(TryOnJob, jid)
    # 404 (not 403) so users can't probe for other people's job ids
    if not j or (j.user_id != user.id and not has_permission(user, "tryon:read_all")):
        raise HTTPException(404, "Job not found")
    return j


@router.get("/quota")
def quota(db: Session = Depends(get_db), user: User = Depends(require("tryon:create"))):
    q = _quota(user)
    used = _used_today(db, user)
    return {"limit": q, "used": used, "remaining": None if q < 0 else max(q - used, 0)}


@router.post("/jobs", response_model=JobOut, status_code=202)
async def create_job(bg: BackgroundTasks, garment_id: int = Form(...), person: UploadFile = File(...),
                     scale: float = Form(1.0, ge=0.4, le=2.5),
                     dx: float = Form(0.0, ge=-0.6, le=0.6),
                     dy: float = Form(0.0, ge=-0.6, le=0.6),
                     db: Session = Depends(get_db), user: User = Depends(require("tryon:create"))):
    g = db.get(Garment, garment_id)
    if not g or not g.is_active:
        raise HTTPException(404, "Garment not found")
    q = _quota(user)
    if q >= 0 and _used_today(db, user) >= q:
        raise HTTPException(429, f"Daily try-on quota ({q}) reached")
    rel = await storage.save_image(person, "people")
    job = TryOnJob(user_id=user.id, garment_id=g.id, person_path=rel,
                   params=json.dumps({"scale": scale, "dx": dx, "dy": dy}))
    db.add(job)
    db.commit()
    log_action(db, user.id, "tryon_create", f"job={job.id} garment={g.id}")
    if get_settings().worker_mode == "inline":
        bg.add_task(process_job, job.id)
    return _out(job)


@router.get("/jobs", response_model=list[JobOut])
def my_jobs(limit: int = 30, db: Session = Depends(get_db), user: User = Depends(require("tryon:read_own"))):
    q = db.query(TryOnJob).filter(TryOnJob.user_id == user.id)
    return [_out(j) for j in q.order_by(TryOnJob.id.desc()).limit(min(limit, 100)).all()]


@router.get("/jobs/{jid}", response_model=JobOut)
def job_status(jid: int, db: Session = Depends(get_db), user: User = Depends(require("tryon:read_own"))):
    return _out(_owned_or_admin(db, jid, user))


@router.get("/jobs/{jid}/result")
def job_result(jid: int, db: Session = Depends(get_db), user: User = Depends(require("tryon:read_own"))):
    j = _owned_or_admin(db, jid, user)
    if j.status != JobStatus.done or not j.result_path:
        raise HTTPException(409, "Result not ready")
    return FileResponse(storage.abs_path(j.result_path), media_type="image/jpeg")


@router.delete("/jobs/{jid}", status_code=204)
def delete_job(jid: int, db: Session = Depends(get_db), user: User = Depends(require("tryon:read_own"))):
    """Privacy: users can delete their photo + result at any time."""
    j = _owned_or_admin(db, jid, user)
    storage.remove(j.person_path)
    storage.remove(j.result_path)
    db.delete(j)
    db.commit()
    log_action(db, user.id, "tryon_delete", str(jid))
