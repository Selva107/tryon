from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from .. import storage
from ..db import get_db
from ..deps import require
from ..models import Garment, User
from ..recommender import dominant_color, recommend

router = APIRouter(prefix="/api/recommend", tags=["recommend"])
OCCASIONS = {"casual", "work", "party", "ethnic", "sport"}


def garment_color(g: Garment, db: Session) -> str | None:
    """Dominant colour, computed once per garment and cached in the database."""
    if g.color_hex:
        return g.color_hex
    from PIL import Image

    from ..engine import cutout_garment

    try:
        out = storage.abs_path(f"cutouts/{g.id}_v2.png")
        img = Image.open(out) if out.exists() else cutout_garment(Image.open(storage.abs_path(g.image_path)))
        g.color_hex = dominant_color(img)
        db.commit()
    except Exception:
        db.rollback()
        return None
    return g.color_hex


@router.get("")
def recommend_outfit(garment_ids: str = Query(..., description="comma separated ids of what is being worn"),
                     occasion: str | None = None, db: Session = Depends(get_db),
                     user: User = Depends(require("catalog:read"))):
    try:
        ids = [int(x) for x in garment_ids.split(",") if x.strip()][:4]
    except ValueError:
        raise HTTPException(422, "garment_ids must be integers")
    if occasion and occasion not in OCCASIONS:
        raise HTTPException(422, f"occasion must be one of {sorted(OCCASIONS)}")
    worn_rows = [g for g in (db.get(Garment, i) for i in ids) if g]
    if not worn_rows:
        raise HTTPException(404, "Garment not found")
    worn = [{"id": g.id, "name": g.name, "category": g.category, "color": garment_color(g, db)} for g in worn_rows]
    rows = db.query(Garment).filter(Garment.is_active.is_(True)).order_by(Garment.id.desc()).limit(200).all()
    catalog = [{"id": g.id, "name": g.name, "category": g.category, "color": garment_color(g, db),
                "image_url": f"/api/garments/{g.id}/image"} for g in rows]
    return recommend(worn, catalog, occasion)
