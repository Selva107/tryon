from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func
from sqlalchemy.orm import Session

from ..audit import log_action
from ..db import get_db
from ..deps import require
from ..models import AuditLog, Role, TryOnJob, User, JobStatus
from ..schemas import UserOut, UserUpdate

router = APIRouter(prefix="/api/admin", tags=["admin"])


@router.get("/users", response_model=list[UserOut])
def users(skip: int = 0, limit: int = 100, db: Session = Depends(get_db),
          _: User = Depends(require("users:manage"))):
    return db.query(User).order_by(User.id).offset(skip).limit(min(limit, 500)).all()


@router.patch("/users/{uid}", response_model=UserOut)
def update_user(uid: int, body: UserUpdate, db: Session = Depends(get_db),
                admin: User = Depends(require("users:manage"))):
    u = db.get(User, uid)
    if not u:
        raise HTTPException(404, "User not found")
    if u.id == admin.id and (body.role not in (None, Role.admin) or body.is_active is False):
        raise HTTPException(400, "Admins cannot demote or disable themselves")
    if body.role is not None:
        u.role = body.role
    if body.is_active is not None:
        u.is_active = body.is_active
    u.token_version += 1  # force re-login so new permissions apply immediately
    db.commit()
    log_action(db, admin.id, "user_update", f"user={uid} role={body.role} active={body.is_active}")
    return u


@router.get("/stats")
def stats(db: Session = Depends(get_db), _: User = Depends(require("stats:read"))):
    by_status = dict(db.query(TryOnJob.status, func.count()).group_by(TryOnJob.status).all())
    by_role = dict(db.query(User.role, func.count()).group_by(User.role).all())
    return {"users_by_role": {k.value: v for k, v in by_role.items()},
            "jobs_by_status": {k.value: v for k, v in by_status.items()},
            "total_jobs": sum(by_status.values())}


@router.get("/audit")
def audit(limit: int = 100, db: Session = Depends(get_db), _: User = Depends(require("audit:read"))):
    rows = db.query(AuditLog).order_by(AuditLog.id.desc()).limit(min(limit, 500)).all()
    return [{"id": r.id, "user_id": r.user_id, "action": r.action, "detail": r.detail,
             "at": r.created_at} for r in rows]
