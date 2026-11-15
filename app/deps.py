"""Authentication + RBAC dependencies."""
import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from .db import get_db
from .models import Role, User
from .security import decode_token

bearer = HTTPBearer(auto_error=False)

# Permission matrix: role -> set of permissions
PERMISSIONS: dict[Role, set[str]] = {
    Role.user: {"tryon:create", "tryon:read_own", "catalog:read"},
    Role.premium: {"tryon:create", "tryon:read_own", "catalog:read", "tryon:hq"},
    Role.staff: {"tryon:create", "tryon:read_own", "catalog:read", "tryon:hq",
                 "catalog:write", "catalog:delete"},
    Role.admin: {"tryon:create", "tryon:read_own", "catalog:read", "tryon:hq",
                 "catalog:write", "catalog:delete", "users:manage", "tryon:read_all",
                 "audit:read", "stats:read"},
}


def has_permission(user: User, perm: str) -> bool:
    return perm in PERMISSIONS.get(user.role, set())


def current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(bearer),
    db: Session = Depends(get_db),
) -> User:
    if creds is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not authenticated",
                            headers={"WWW-Authenticate": "Bearer"})
    try:
        data = decode_token(creds.credentials, "access")
    except jwt.PyJWTError:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired token")
    user = db.get(User, int(data["sub"]))
    if not user or not user.is_active or user.token_version != data.get("tv"):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Session revoked or user disabled")
    return user


def require(*perms: str):
    """Dependency factory: user must hold ALL listed permissions."""

    def checker(user: User = Depends(current_user)) -> User:
        missing = [p for p in perms if not has_permission(user, p)]
        if missing:
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"Missing permission: {', '.join(missing)}")
        return user

    return checker


def client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "unknown")


def optional_user(
    creds: HTTPAuthorizationCredentials | None = Depends(bearer),
    db: Session = Depends(get_db),
) -> User | None:
    """Like current_user but returns None for guests / bad tokens (public storefront pages)."""
    if creds is None:
        return None
    try:
        data = decode_token(creds.credentials, "access")
        user = db.get(User, int(data["sub"]))
    except Exception:  # noqa: BLE001
        return None
    return user if user and user.is_active and user.token_version == data.get("tv") else None
