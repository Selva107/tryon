import io
import os
import tempfile

_tmp = tempfile.mkdtemp()
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp}/t.db"
os.environ["STORAGE_DIR"] = f"{_tmp}/storage"
os.environ["SEED_DEMO"] = "false"
os.environ["SECRET_KEY"] = "test-secret-key-test-secret-key-123"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from app import ratelimit  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def c():
    with TestClient(app) as client:
        yield client


@pytest.fixture(autouse=True)
def _reset_rl():
    ratelimit.reset()


def png(color=(255, 255, 255), size=(300, 500), shirt=False):
    im = Image.new("RGB", size, color)
    if shirt:
        d = ImageDraw.Draw(im)
        d.rectangle([40, 60, size[0] - 40, size[1] - 60], fill=(200, 30, 60))
    b = io.BytesIO()
    im.save(b, "PNG")
    b.seek(0)
    return b


def login(c, email, pw):
    r = c.post("/api/auth/login", json={"email": email, "password": pw})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def test_unauthenticated_blocked(c):
    assert c.get("/api/garments").status_code == 401
    assert c.get("/api/admin/users").status_code == 401


def test_register_login_and_role_is_user(c):
    r = c.post("/api/auth/register", json={"email": "a@x.com", "password": "password1", "role": "admin"})
    assert r.status_code == 201 and r.json()["role"] == "user"
    assert c.post("/api/auth/register", json={"email": "a@x.com", "password": "password1"}).status_code == 409
    assert c.post("/api/auth/login", json={"email": "a@x.com", "password": "wrong"}).status_code == 401


def test_rbac_matrix(c):
    c.post("/api/auth/register", json={"email": "u@x.com", "password": "password1"})
    u = login(c, "u@x.com", "password1")
    adm = login(c, "admin@example.com", "Admin@12345")
    # normal user cannot upload garments or hit admin routes
    assert c.post("/api/garments", headers=u, data={"name": "n", "category": "shirt"},
                  files={"image": ("g.png", png(shirt=True), "image/png")}).status_code == 403
    assert c.get("/api/admin/users", headers=u).status_code == 403
    # admin can
    r = c.post("/api/garments", headers=adm, data={"name": "Red Shirt", "category": "shirt"},
               files={"image": ("g.png", png(shirt=True), "image/png")})
    assert r.status_code == 201
    assert c.get("/api/admin/users", headers=adm).status_code == 200
    assert c.get("/api/admin/stats", headers=adm).status_code == 200


def test_invalid_upload_rejected(c):
    adm = login(c, "admin@example.com", "Admin@12345")
    r = c.post("/api/garments", headers=adm, data={"name": "x", "category": "shirt"},
               files={"image": ("g.png", io.BytesIO(b"not an image"), "image/png")})
    assert r.status_code == 400


def test_full_tryon_flow_and_isolation(c):
    import time
    c.post("/api/auth/register", json={"email": "v@x.com", "password": "password1"})
    c.post("/api/auth/register", json={"email": "w@x.com", "password": "password1"})
    v, w = login(c, "v@x.com", "password1"), login(c, "w@x.com", "password1")
    gid = c.get("/api/garments", headers=v).json()[0]["id"]
    r = c.post("/api/tryon/jobs", headers=v, data={"garment_id": gid},
               files={"person": ("p.png", png((180, 200, 220)), "image/png")})
    assert r.status_code == 202
    jid = r.json()["id"]
    for _ in range(30):
        j = c.get(f"/api/tryon/jobs/{jid}", headers=v).json()
        if j["status"] in ("done", "failed"):
            break
        time.sleep(0.2)
    assert j["status"] == "done", j
    img = c.get(j["result_url"], headers=v)
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    # other user cannot see it; admin can
    assert c.get(f"/api/tryon/jobs/{jid}", headers=w).status_code == 404
    adm = login(c, "admin@example.com", "Admin@12345")
    assert c.get(f"/api/tryon/jobs/{jid}", headers=adm).status_code == 200
    # owner deletes
    assert c.delete(f"/api/tryon/jobs/{jid}", headers=v).status_code == 204
    assert c.get(f"/api/tryon/jobs/{jid}", headers=v).status_code == 404


def test_quota_enforced(c):
    from app.config import get_settings
    s = get_settings()
    old = s.quota_user
    s.quota_user = 1
    try:
        c.post("/api/auth/register", json={"email": "q@x.com", "password": "password1"})
        q = login(c, "q@x.com", "password1")
        gid = c.get("/api/garments", headers=q).json()[0]["id"]
        mk = lambda: c.post("/api/tryon/jobs", headers=q, data={"garment_id": gid},
                            files={"person": ("p.png", png(), "image/png")})
        assert mk().status_code == 202
        assert mk().status_code == 429
    finally:
        s.quota_user = old


def test_admin_role_change_revokes_tokens(c):
    c.post("/api/auth/register", json={"email": "s@x.com", "password": "password1"})
    s = login(c, "s@x.com", "password1")
    uid = c.get("/api/auth/me", headers=s).json()["id"]
    adm = login(c, "admin@example.com", "Admin@12345")
    assert c.patch(f"/api/admin/users/{uid}", headers=adm, json={"role": "staff"}).status_code == 200
    assert c.get("/api/auth/me", headers=s).status_code == 401  # old token revoked
    s2 = login(c, "s@x.com", "password1")
    r = c.post("/api/garments", headers=s2, data={"name": "Jacket", "category": "jacket"},
               files={"image": ("g.png", png(shirt=True), "image/png")})
    assert r.status_code == 201  # staff may manage catalog
    assert c.get("/api/admin/users", headers=s2).status_code == 403  # but not users


def test_admin_cannot_demote_self(c):
    adm = login(c, "admin@example.com", "Admin@12345")
    me = c.get("/api/auth/me", headers=adm).json()
    assert c.patch(f"/api/admin/users/{me['id']}", headers=adm, json={"role": "user"}).status_code == 400


def test_garment_cutout_is_transparent_png(c):
    adm = login(c, "admin@example.com", "Admin@12345")
    gid = c.get("/api/garments", headers=adm).json()[0]["id"]
    r = c.get(f"/api/garments/{gid}/cutout", headers=adm)
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    im = Image.open(io.BytesIO(r.content))
    assert im.mode == "RGBA"
    assert c.get(f"/api/garments/{gid}/cutout").status_code == 401


def test_body_profile_private_and_validated(c):
    c.post("/api/auth/register", json={"email": "p1@x.com", "password": "password1"})
    c.post("/api/auth/register", json={"email": "p2@x.com", "password": "password1"})
    a, b = login(c, "p1@x.com", "password1"), login(c, "p2@x.com", "password1")
    assert c.get("/api/profile", headers=a).status_code == 404
    assert c.get("/api/profile").status_code == 401
    r = c.put("/api/profile", headers=a, json={"height_cm": 172, "chest_cm": 92.5, "size": "S", "depth_ratio": 0.66})
    assert r.status_code == 200 and r.json()["size"] == "S"
    assert c.put("/api/profile", headers=a, json={"height_cm": 20}).status_code == 422          # absurd height rejected
    assert c.put("/api/profile", headers=a, json={"height_cm": 172, "size": "HUGE"}).status_code == 422
    assert c.get("/api/profile", headers=b).status_code == 404                                  # other user sees nothing
    assert c.get("/api/profile", headers=a).json()["chest_cm"] == 92.5
    assert c.delete("/api/profile", headers=a).status_code == 204
    assert c.get("/api/profile", headers=a).status_code == 404


def test_login_rate_limit(c):
    codes = [c.post("/api/auth/login", json={"email": "z@x.com", "password": "bad"}).status_code
             for _ in range(25)]
    assert 429 in codes


def test_recommendations_and_new_categories(c):
    adm = login(c, "admin@example.com", "Admin@12345")
    ids = {}
    for name, cat in (("Blue shirt", "shirt"), ("Black trousers", "trousers"), ("Denim skirt", "skirt")):
        r = c.post("/api/garments", headers=adm, data={"name": name, "category": cat},
                   files={"image": ("g.png", png((40, 80, 180), shirt=True), "image/png")})
        assert r.status_code == 201, r.text
        ids[cat] = r.json()["id"]
    assert c.post("/api/garments", headers=adm, data={"name": "x", "category": "spaceship"},
                  files={"image": ("g.png", png(), "image/png")}).status_code == 422
    r = c.get(f"/api/recommend?garment_ids={ids['shirt']}", headers=adm)
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["palette"] and d["shoes"] and d["accessories"]
    assert {g["category"] for g in d["garments"]} <= {"trousers", "pants", "jeans", "skirt", "palazzo", "shorts", "leggings"}
    assert c.get(f"/api/recommend?garment_ids={ids['shirt']}&occasion=bogus", headers=adm).status_code == 422
    assert c.get("/api/recommend?garment_ids=999999", headers=adm).status_code == 404
    assert c.get("/api/recommend?garment_ids=abc", headers=adm).status_code == 422
    assert c.get(f"/api/recommend?garment_ids={ids['shirt']}").status_code == 401


def test_storefront_flow(c):
    """Public browse -> signup -> bag -> order (needs the demo catalog)."""
    from app.db import SessionLocal
    from app.seed import seed_demo
    with SessionLocal() as db:
        seed_demo(db)
    r = c.get("/api/shop/products?page_size=5")
    assert r.status_code == 200 and r.json()["items"]
    gid = r.json()["items"][0]["id"]
    assert c.get(f"/api/shop/products/{gid}/image").status_code == 200
    assert c.get("/api/shop/facets").json()["categories"]
    c.post("/api/auth/register", json={"email": "shopper@example.com", "password": "Shopper@12345", "full_name": "S"})
    tok = c.post("/api/auth/login", json={"email": "shopper@example.com", "password": "Shopper@12345"}).json()["access_token"]
    h = {"Authorization": f"Bearer {tok}"}
    size = c.get(f"/api/shop/products/{gid}").json()["sizes"][0]["size"]
    assert c.post("/api/shop/bag", json={"garment_id": gid, "size": size, "qty": 1}, headers=h).status_code == 201
    assert c.get("/api/shop/bag", headers=h).json()["count"] == 1
    addr = {"name": "Test User", "phone": "9876543210", "line1": "1 Main St", "city": "Chennai", "state": "TN", "pincode": "600001"}
    o = c.post("/api/shop/orders", json={"address": addr, "payment_method": "cod"}, headers=h)
    assert o.status_code == 201, o.text
    assert c.get("/api/shop/bag", headers=h).json()["count"] == 0
