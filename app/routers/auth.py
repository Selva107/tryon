import jwt
from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from .. import ratelimit
from ..audit import log_action
from ..config import get_settings
from ..db import get_db
from ..deps import client_ip, current_user
from ..models import Role, User
from ..schemas import LoginIn, RefreshIn, RegisterIn, TokenOut, UserOut
from ..security import (create_access_token, create_refresh_token, decode_token,
                        hash_password, verify_password)

router = APIRouter(prefix="/api/auth", tags=["auth"])


def _limit(request: Request, scope: str):
    if not ratelimit.hit(f"{scope}:{client_ip(request)}", get_settings().auth_rate_limit_per_min):
        raise HTTPException(429, "Too many requests, slow down")


def _tokens(u: User) -> TokenOut:
    return TokenOut(access_token=create_access_token(u.id, u.token_version),
                    refresh_token=create_refresh_token(u.id, u.token_version))


@router.post("/register", response_model=UserOut, status_code=201)
def register(body: RegisterIn, request: Request, db: Session = Depends(get_db)):
    _limit(request, "register")
    email = body.email.lower()
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(409, "Email already registered")
    # Self-registration ALWAYS yields the lowest role; admins promote users.
    u = User(email=email, full_name=body.full_name, password_hash=hash_password(body.password),
             role=Role.user)
    db.add(u)
    db.commit()
    log_action(db, u.id, "register", email)
    return u


@router.post("/login", response_model=TokenOut)
def login(body: LoginIn, request: Request, db: Session = Depends(get_db)):
    _limit(request, "login")
    u = db.query(User).filter(User.email == body.email.lower()).first()
    if not u or not verify_password(body.password, u.password_hash) or not u.is_active:
        log_action(db, u.id if u else None, "login_failed", body.email.lower())
        raise HTTPException(401, "Invalid credentials")
    log_action(db, u.id, "login", "")
    return _tokens(u)


@router.post("/refresh", response_model=TokenOut)
def refresh(body: RefreshIn, request: Request, db: Session = Depends(get_db)):
    _limit(request, "refresh")
    try:
        data = decode_token(body.refresh_token, "refresh")
    except jwt.PyJWTError:
        raise HTTPException(401, "Invalid refresh token")
    u = db.get(User, int(data["sub"]))
    if not u or not u.is_active or u.token_version != data.get("tv"):
        raise HTTPException(401, "Session revoked")
    return _tokens(u)


@router.post("/logout-all", status_code=204)
def logout_all(user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Revoke every token issued to this user (all devices)."""
    user.token_version += 1
    db.commit()
    log_action(db, user.id, "logout_all", "")


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(current_user)):
    return user
