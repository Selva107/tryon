"""Fixed-window rate limiter. Uses Redis when configured (shared across replicas),
otherwise an in-process dict (fine for single-instance dev)."""
import time
from collections import defaultdict

from .config import get_settings

_mem: dict[str, tuple[int, int]] = defaultdict(lambda: (0, 0))
_redis = None


def _get_redis():
    global _redis
    url = get_settings().redis_url
    if not url:
        return None
    if _redis is None:
        import redis

        _redis = redis.Redis.from_url(url, socket_timeout=1)
    return _redis


def hit(key: str, limit: int, window_s: int = 60) -> bool:
    """Returns True if the request is allowed."""
    r = _get_redis()
    if r is not None:
        try:
            k = f"rl:{key}:{int(time.time() // window_s)}"
            n = r.incr(k)
            if n == 1:
                r.expire(k, window_s)
            return n <= limit
        except Exception:
            pass  # fail open if Redis is down
    bucket = int(time.time() // window_s)
    b, n = _mem[key]
    if b != bucket:
        b, n = bucket, 0
    n += 1
    _mem[key] = (b, n)
    return n <= limit


def reset():
    _mem.clear()
