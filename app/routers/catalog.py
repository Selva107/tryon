from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from ..audit import log_action
from ..db import get_db
from ..deps import require
from ..models import Garment, User
from ..schemas import GarmentOut
from .. import storage

router = APIRouter(prefix="/api/garments", tags=["catalog"])

CATEGORIES = {"shirt", "tshirt", "top", "blouse", "sweater", "hoodie", "jacket", "blazer", "coat", "dress", "gown", "saree", "kurta",
              "jumpsuit", "pants", "jeans", "trousers", "shorts", "skirt", "leggings", "palazzo"}


def _out(g: Garment) -> GarmentOut:
    o = GarmentOut.model_validate(g)
    o.image_url = f"/api/garments/{g.id}/image"
    return o


@router.get("", response_model=list[GarmentOut])
def list_garments(category: str | None = None, db: Session = Depends(get_db),
                  user: User = Depends(require("catalog:read"))):
    q = db.query(Garment)
    if user.role.value not in ("staff", "admin"):
        q = q.filter(Garment.is_active.is_(True))
    if category:
        q = q.filter(Garment.category == category.lower())
    return [_out(g) for g in q.order_by(Garment.id.desc()).all()]


@router.get("/{gid}/image")
def garment_image(gid: int, db: Session = Depends(get_db), _: User = Depends(require("catalog:read"))):
    g = db.get(Garment, gid)
    if not g:
        raise HTTPException(404, "Not found")
    p = storage.abs_path(g.image_path)
    if not p.exists():
        raise HTTPException(404, "Garment image file is missing on disk (re-upload it or reset the demo data)")
    return FileResponse(p)


@router.get("/{gid}/cutout")
def garment_cutout(gid: int, db: Session = Depends(get_db), _: User = Depends(require("catalog:read"))):
    """Transparent-background PNG of the garment (used by the live camera mode). Cached on disk."""
    from PIL import Image

    from ..engine import cutout_garment

    g = db.get(Garment, gid)
    if not g:
        raise HTTPException(404, "Not found")
    if not storage.abs_path(g.image_path).exists():
        raise HTTPException(404, "Garment image file is missing on disk (re-upload it or reset the demo data)")
    out = storage.abs_path(f"cutouts/{gid}_v2.png")  # v2: GrabCut + defringe (old caches ignored)
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        cutout_garment(Image.open(storage.abs_path(g.image_path))).save(out, "PNG")
    return FileResponse(out, media_type="image/png")


@router.post("", response_model=GarmentOut, status_code=201)
async def create_garment(name: str = Form(..., max_length=160), category: str = Form(...),
                         image: UploadFile = File(...), db: Session = Depends(get_db),
                         user: User = Depends(require("catalog:write"))):
    category = category.lower()
    if category not in CATEGORIES:
        raise HTTPException(422, f"category must be one of {sorted(CATEGORIES)}")
    rel = await storage.save_image(image, "garments")
    g = Garment(name=name, category=category, image_path=rel, created_by=user.id)
    db.add(g)
    db.commit()
    log_action(db, user.id, "garment_create", f"{g.id}:{name}")
    return _out(g)


@router.delete("/{gid}", status_code=204)
def delete_garment(gid: int, db: Session = Depends(get_db), user: User = Depends(require("catalog:delete"))):
    g = db.get(Garment, gid)
    if not g:
        raise HTTPException(404, "Not found")
    g.is_active = False  # soft delete keeps past try-on jobs valid
    db.commit()
    log_action(db, user.id, "garment_delete", str(gid))
