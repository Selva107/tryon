from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..audit import log_action
from ..db import get_db
from ..deps import current_user
from ..models import BodyProfile, User
from ..schemas import ProfileIn, ProfileOut

router = APIRouter(prefix="/api/profile", tags=["profile"])


@router.get("", response_model=ProfileOut)
def get_profile(db: Session = Depends(get_db), user: User = Depends(current_user)):
    p = db.query(BodyProfile).filter(BodyProfile.user_id == user.id).first()
    if not p:
        raise HTTPException(404, "No body profile saved yet")
    return p


@router.put("", response_model=ProfileOut)
def save_profile(body: ProfileIn, db: Session = Depends(get_db), user: User = Depends(current_user)):
    """Each user can only ever read/write their own profile (body data is personal)."""
    p = db.query(BodyProfile).filter(BodyProfile.user_id == user.id).first()
    if not p:
        p = BodyProfile(user_id=user.id, height_cm=body.height_cm)
        db.add(p)
    for k, v in body.model_dump().items():
        setattr(p, k, v)
    db.commit()
    db.refresh(p)
    log_action(db, user.id, "profile_save", f"size={p.size}")
    return p


@router.delete("", status_code=204)
def delete_profile(db: Session = Depends(get_db), user: User = Depends(current_user)):
    """Privacy: the user can delete their body data at any time."""
    db.query(BodyProfile).filter(BodyProfile.user_id == user.id).delete()
    db.commit()
    log_action(db, user.id, "profile_delete", "")
