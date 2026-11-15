from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "Virtual Try-On Fashion System"
    env: str = "dev"  # dev | prod

    # Security
    secret_key: str = "change-me-in-production-please-use-32+chars"
    access_token_minutes: int = 30
    refresh_token_days: int = 7

    # Data
    database_url: str = "sqlite:///./tryon.db"
    storage_dir: Path = Path("./storage")
    max_upload_mb: int = 8

    # Redis (rate limiting / shared state). Empty -> in-memory fallback.
    redis_url: str = ""

    # inline = API processes jobs in background tasks; external = separate worker.py processes
    worker_mode: str = "inline"

    # Try-on engine: "overlay" (built-in) | "hf" (Hugging Face Space, e.g. IDM-VTON) | "catvton" (self-hosted gpu_service) | "http" (your own model service)
    tryon_engine: str = "overlay"
    tryon_hf_space: str = "yisol/IDM-VTON"
    hf_token: str = ""            # optional, raises the Space quota
    hf_denoise_steps: int = 30
    tryon_custom_mask: bool = True   # build our own pose+parsing agnostic mask for the AI engines (needs requirements-ai.txt)
    tryon_fallback: bool = False   # if the AI engine fails, fall back to the built-in overlay
    tryon_steps: int = 16         # fewer denoising steps = faster (EfficientVITON/CatVTON style)
    tryon_http_url: str = ""
    tryon_http_key: str = ""

    # Quotas: try-ons per day per role (-1 = unlimited)
    quota_user: int = 10
    quota_premium: int = 100
    quota_staff: int = -1
    quota_admin: int = -1

    # Rate limit: requests per minute per client on auth endpoints
    auth_rate_limit_per_min: int = 20

    # Bootstrap admin (created on first start if set)
    bootstrap_admin_email: str = "admin@example.com"
    bootstrap_admin_password: str = "Admin@12345"

    # demo storefront: generate a sample catalog (with drawn product photos) on first start when the catalog is empty
    seed_demo: bool = True

    # shop
    free_shipping_over: int = 999
    shipping_fee: int = 79

    cors_origins: str = "*"


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.storage_dir.mkdir(parents=True, exist_ok=True)
    if not s.secret_key.strip():           # `SECRET_KEY=` left empty in .env: make one and keep it so logins survive restarts
        import secrets

        kf = s.storage_dir / ".secret_key"
        if not kf.exists():
            kf.write_text(secrets.token_urlsafe(48))
        s.secret_key = kf.read_text().strip()
    for sub in ("people", "garments", "results"):
        (s.storage_dir / sub).mkdir(parents=True, exist_ok=True)
    return s
