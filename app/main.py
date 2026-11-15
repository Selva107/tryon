import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import get_settings
from .db import Base, SessionLocal, engine
from .models import Role, User
from .routers import admin, auth, catalog, profile, recommend, shop, tryon
from .security import hash_password

logging.basicConfig(level=logging.INFO)
settings = get_settings()
FRONTEND = Path(__file__).resolve().parent.parent / "frontend"


def migrate():
    """Tiny additive migration so existing databases keep their data."""
    from sqlalchemy import inspect, text

    cols = {c["name"] for c in inspect(engine).get_columns("tryon_jobs")}
    if "params" not in cols:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE tryon_jobs ADD COLUMN params TEXT"))
    gcols = {c["name"] for c in inspect(engine).get_columns("garments")}
    for name, ddl in (("color_hex", "VARCHAR(7)"), ("brand", "VARCHAR(80) DEFAULT ''"), ("description", "TEXT DEFAULT ''"),
                      ("price", "INTEGER DEFAULT 0"), ("mrp", "INTEGER DEFAULT 0"), ("gender", "VARCHAR(12) DEFAULT 'unisex'"),
                      ("fabric", "VARCHAR(80) DEFAULT ''"), ("fit_type", "VARCHAR(16) DEFAULT 'regular'"),
                      ("elasticity", "FLOAT DEFAULT 0.1"), ("occasions", "VARCHAR(160) DEFAULT ''"), ("tags", "VARCHAR(200) DEFAULT ''"),
                      ("sizes", "TEXT DEFAULT '[]'"), ("rating", "FLOAT DEFAULT 0"), ("rating_count", "INTEGER DEFAULT 0")):
        if name not in gcols:
            with engine.begin() as conn:
                conn.execute(text(f"ALTER TABLE garments ADD COLUMN {name} {ddl}"))


def bootstrap():
    Base.metadata.create_all(engine)
    migrate()
    db = SessionLocal()
    try:
        email = settings.bootstrap_admin_email.lower()
        if email and not db.query(User).filter(User.email == email).first():
            db.add(User(email=email, full_name="Administrator", role=Role.admin,
                        password_hash=hash_password(settings.bootstrap_admin_password)))
            db.commit()
            logging.info("Bootstrap admin created: %s", email)
        if settings.seed_demo:
            from .seed import seed_demo

            seed_demo(db)
    finally:
        db.close()


@asynccontextmanager
async def lifespan(_: FastAPI):
    if settings.env == "prod" and settings.secret_key.startswith("change-me"):
        raise RuntimeError("Set SECRET_KEY before running in production")
    bootstrap()
    yield


app = FastAPI(title=settings.app_name, version="1.0.0", lifespan=lifespan)
origins = [o.strip() for o in settings.cors_origins.split(",")]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])

for r in (auth.router, catalog.router, tryon.router, profile.router, recommend.router, shop.router, admin.router):
    app.include_router(r)


@app.get("/api/health")
def health():
    return {"status": "ok"}


if FRONTEND.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(FRONTEND / "shop.html")          # the storefront

    @app.get("/studio", include_in_schema=False)
    def studio():
        return FileResponse(FRONTEND / "studio.html")        # live try-on studio + staff/admin tools
