import hashlib
import hmac
import os
from datetime import datetime, timedelta, timezone

import jwt

from .config import get_settings

ALGO = "HS256"
_ITER = 200_000


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, _ITER)
    return f"pbkdf2${_ITER}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, it, salt, dk = stored.split("$")
        calc = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), int(it))
        return hmac.compare_digest(calc.hex(), dk)
    except Exception:
        return False


def _make_token(user_id: int, token_version: int, kind: str, delta: timedelta) -> str:
    s = get_settings()
    now = datetime.now(timezone.utc)
    payload = {"sub": str(user_id), "tv": token_version, "typ": kind, "iat": now, "exp": now + delta}
    return jwt.encode(payload, s.secret_key, algorithm=ALGO)


def create_access_token(user_id: int, token_version: int) -> str:
    return _make_token(user_id, token_version, "access", timedelta(minutes=get_settings().access_token_minutes))


def create_refresh_token(user_id: int, token_version: int) -> str:
    return _make_token(user_id, token_version, "refresh", timedelta(days=get_settings().refresh_token_days))


def decode_token(token: str, expected_type: str) -> dict:
    data = jwt.decode(token, get_settings().secret_key, algorithms=[ALGO])
    if data.get("typ") != expected_type:
        raise jwt.InvalidTokenError("wrong token type")
    return data
