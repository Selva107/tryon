"""Demo catalog: ~40 products with drawn photos, brands, prices, size charts and occasions.
Runs automatically on first start when SEED_DEMO=true and the catalog is empty (or: python -m app.seed)."""
from __future__ import annotations

import json
import logging
import random
import uuid

from . import demo_art
from .config import get_settings
from .models import Garment

log = logging.getLogger("tryon.seed")

BRANDS = {"men": ["Northfold", "Stride & Co", "Denim Lab", "Urbanline"], "women": ["Aarna", "Kora", "Ember Wear", "Loom & Thread"]}
SIZES_TOP = [("XS", 82, 36), ("S", 90, 38.5), ("M", 98, 41.5), ("L", 106, 44), ("XL", 114, 46.5), ("XXL", 122, 49)]
WAIST_IN = [28, 30, 32, 34, 36, 38, 40]

# (kind/category, display name, colour, pattern, accent, gender, fabric, fit, elasticity, occasions, tags, price, discount%)
CATALOG = [
    ("tshirt", "Striped Crew Neck T-Shirt", "#2e6f95", "stripes", "#f4f1ea", "men", "cotton jersey", "regular", 0.25, "casual", "striped,casual", 699, 40),
    ("tshirt", "Essential Cotton Tee", "#f2f2f2", "solid", "#fff", "unisex", "cotton jersey", "regular", 0.25, "casual,sport", "casual,basic", 499, 30),
    ("tshirt", "Black Oversized Tee", "#1c1c1c", "solid", "#fff", "unisex", "cotton jersey", "oversized", 0.2, "casual", "streetwear,casual", 799, 35),
    ("tshirt", "Olive Polka Tee", "#6b7a2f", "dots", "#e8e2c4", "women", "cotton jersey", "regular", 0.25, "casual", "printed,casual", 649, 25),
    ("shirt", "Blue Checked Casual Shirt", "#3a5a9a", "checks", "#dfe6f5", "men", "cotton", "regular", 0.1, "casual,work", "checked,casual", 1299, 45),
    ("shirt", "Crisp White Formal Shirt", "#f4f4f0", "solid", "#fff", "men", "cotton", "slim", 0.08, "work,wedding", "formal,office,tailored", 1499, 40),
    ("shirt", "Sky Blue Oxford Shirt", "#87b7dd", "solid", "#fff", "men", "cotton", "regular", 0.1, "work,casual", "office", 1399, 30),
    ("shirt", "Maroon Striped Shirt", "#7a2f3d", "vstripes", "#e6c9a8", "men", "cotton", "slim", 0.1, "party,casual", "striped,party", 1199, 50),
    ("blouse", "Blush Pink Blouse", "#f4c6c6", "solid", "#fff", "women", "georgette", "regular", 0.15, "work,party", "formal,feminine", 999, 40),
    ("blouse", "Teal Satin Blouse", "#1f7a7a", "solid", "#fff", "women", "satin", "regular", 0.15, "party,work", "party,satin", 1299, 35),
    ("top", "Striped Knit Top", "#d9c3a0", "vstripes", "#7a5a3a", "women", "cotton knit", "slim", 0.5, "casual", "casual,striped", 749, 30),
    ("sweater", "Rust Crew Sweater", "#8c3b2a", "solid", "#fff", "unisex", "wool blend", "regular", 0.3, "casual", "winter", 1799, 40),
    ("sweater", "Navy Knit Sweater", "#1b2a49", "solid", "#fff", "men", "wool blend", "regular", 0.3, "casual,work", "winter,office", 1899, 35),
    ("hoodie", "Charcoal Pullover Hoodie", "#5b5f66", "solid", "#fff", "unisex", "fleece", "relaxed", 0.3, "casual,sport", "streetwear,lounge", 1499, 40),
    ("hoodie", "Maroon Zip Hoodie", "#6d1f2f", "solid", "#fff", "men", "fleece", "relaxed", 0.3, "casual,sport", "streetwear", 1599, 30),
    ("jacket", "Black Bomber Jacket", "#2b2b2b", "solid", "#fff", "men", "polyester", "regular", 0.1, "casual,party", "streetwear,winter", 2499, 45),
    ("jacket", "Olive Utility Jacket", "#6b7a2f", "solid", "#fff", "women", "cotton twill", "regular", 0.1, "casual", "utility", 2299, 35),
    ("blazer", "Navy Tailored Blazer", "#1b2a49", "solid", "#fff", "men", "wool", "slim", 0.1, "work,wedding,party", "formal,tailored,office", 3999, 50),
    ("blazer", "Beige Linen Blazer", "#d6c3a3", "solid", "#fff", "women", "linen", "regular", 0.1, "work,casual", "formal,summer", 3499, 40),
    ("kurta", "Crimson Festive Kurta", "#c0392b", "solid", "#fff", "men", "cotton silk", "regular", 0.1, "ethnic,wedding,party", "festive,embroidered", 1899, 45),
    ("kurta", "Mustard Cotton Kurta", "#d6a21c", "solid", "#fff", "women", "cotton", "regular", 0.1, "ethnic,casual", "festive", 1299, 40),
    ("kurta", "Ivory Chikankari Kurta", "#efe6d2", "vstripes", "#d9c8a0", "men", "cotton", "regular", 0.1, "ethnic,wedding", "festive,embroidered", 2199, 50),
    ("dress", "Emerald Floral Dress", "#1e6e5a", "floral", "#f4b6c2", "women", "georgette", "regular", 0.2, "party,wedding,casual", "floral,party", 2499, 40),
    ("dress", "Navy Polka Midi Dress", "#1b2a49", "dots", "#f2f2f2", "women", "crepe", "regular", 0.2, "work,party", "office,party", 2199, 35),
    ("dress", "Coral Summer Dress", "#ee7d2b", "solid", "#fff", "women", "cotton", "relaxed", 0.2, "casual,party", "summer", 1799, 30),
    ("jeans", "Classic Blue Jeans", "#3c5a96", "denim", "#fff", "men", "denim", "slim", 0.3, "casual", "denim,casual", 1999, 45),
    ("jeans", "Dark Indigo Straight Jeans", "#1f2f55", "denim", "#fff", "men", "denim", "regular", 0.25, "casual,work", "denim", 2199, 40),
    ("jeans", "Light Wash Skinny Jeans", "#7aa0d4", "denim", "#fff", "women", "denim", "slim", 0.4, "casual", "denim", 1899, 40),
    ("trousers", "Khaki Chinos", "#b9a58a", "solid", "#fff", "men", "cotton twill", "slim", 0.2, "work,casual", "office", 1699, 40),
    ("trousers", "Charcoal Formal Trousers", "#36454f", "solid", "#fff", "men", "wool blend", "regular", 0.15, "work,wedding", "formal,office,tailored", 2299, 45),
    ("trousers", "Ivory Tailored Trousers", "#efe6d2", "solid", "#fff", "women", "crepe", "regular", 0.15, "work,party", "formal", 1999, 35),
    ("shorts", "Olive Cargo Shorts", "#6b7a2f", "solid", "#fff", "men", "cotton twill", "relaxed", 0.15, "casual,sport", "casual,summer", 1099, 40),
    ("shorts", "Navy Sports Shorts", "#1b2a49", "solid", "#fff", "unisex", "polyester", "regular", 0.5, "sport,casual", "sport", 799, 30),
    ("skirt", "Berry Pleated Skirt", "#aa285a", "solid", "#fff", "women", "crepe", "regular", 0.2, "party,work", "pleated", 1399, 40),
    ("skirt", "Black A-Line Skirt", "#1c1c1c", "solid", "#fff", "women", "crepe", "regular", 0.2, "work,party", "formal", 1299, 35),
    ("leggings", "Black Stretch Leggings", "#222222", "solid", "#fff", "women", "cotton elastane", "slim", 0.85, "sport,casual", "sport,lounge", 699, 30),
    ("palazzo", "Mustard Dotted Palazzo", "#e0b34a", "dots", "#7a2f2f", "women", "cotton", "relaxed", 0.2, "ethnic,casual", "festive,printed", 999, 40),
    ("palazzo", "Teal Flowy Palazzo", "#1f7a7a", "solid", "#fff", "women", "georgette", "relaxed", 0.2, "ethnic,party", "festive", 1199, 40),
]
TOPS = {"tshirt", "shirt", "blouse", "top", "sweater", "hoodie", "jacket", "blazer", "kurta", "dress"}


def _sizes(kind: str, gender: str, rnd: random.Random) -> list[dict]:
    out = []
    if kind in ("jeans", "trousers", "shorts", "skirt", "leggings", "palazzo"):
        for w in WAIST_IN:
            waist = w * 2.54
            out.append({"size": f"W{w}", "stock": rnd.choice([0, 3, 6, 9, 12, 14]),
                        "chart": {"waist": round(waist, 1), "hip": round(waist + (16 if gender == "women" else 12), 1),
                                  "length": {"shorts": 48, "skirt": 62}.get(kind, 102)}})
        return out
    for name, chest, shoulder in SIZES_TOP:
        off = 12 if gender == "women" else 9
        length = {"kurta": 92, "dress": 100, "blazer": 72, "jacket": 68, "hoodie": 68, "top": 56, "blouse": 60}.get(kind, 69) + SIZES_TOP.index((name, chest, shoulder)) * 1.6
        c = {"shoulder": shoulder - (1.5 if gender == "women" else 0), "chest": chest - (2 if gender == "women" else 0),
             "waist": chest - off, "length": round(length, 1)}
        if kind in ("dress", "kurta"):
            c["hip"] = chest + 4
        out.append({"size": name, "stock": rnd.choice([0, 2, 5, 8, 12, 15]), "chart": c})
    return out


def seed_demo(db) -> int:
    if db.query(Garment).count():
        return 0
    s = get_settings()
    rnd = random.Random(7)
    n = 0
    for i, row in enumerate(CATALOG):
        kind, name, color, pattern, accent, gender, fabric, fit, elast, occ, tags, price, off = row
        img = demo_art.render(kind, color, pattern, accent, seed=i + 1)
        rel = f"garments/{uuid.uuid4().hex}.png"
        img.save(s.storage_dir / rel, "PNG")
        mrp = int(round(price / (1 - off / 100) / 10) * 10)
        brand = rnd.choice(BRANDS["women" if gender == "women" else "men"])
        sizes = _sizes(kind, gender, rnd)
        for z in sizes[2:4]:
            z["stock"] = max(z["stock"], 4)           # make sure the common sizes are available
        db.add(Garment(
            name=name, category=kind, image_path=rel, color_hex=color, brand=brand, gender=gender, fabric=fabric, fit_type=fit,
            elasticity=float(elast), occasions=occ, tags=tags, price=price, mrp=mrp, sizes=json.dumps(sizes),
            description=f"{name} by {brand}. Made from {fabric} in a {fit} fit. Try it on virtually before you buy: "
                        f"the size chart on this page is matched against your own measurements.",
            rating=round(rnd.uniform(3.6, 4.7), 1), rating_count=rnd.randint(12, 480)))
        n += 1
    db.commit()
    log.info("Seeded %d demo products", n)
    return n


if __name__ == "__main__":
    from .db import SessionLocal

    with SessionLocal() as _db:
        print("seeded", seed_demo(_db))
