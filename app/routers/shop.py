"""Storefront API: browse/search/filter, product page, wishlist, bag, checkout (demo), reviews, fit + style scores."""
import json
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from .. import scoring, storage
from ..audit import log_action
from ..config import get_settings
from ..db import get_db
from ..deps import optional_user, require
from ..models import BodyProfile, CartItem, Garment, Order, OrderItem, Review, User, WishlistItem
from ..recommender import color_name
from ..shop_schemas import (CartIn, CartPatch, OrderIn, ProductIn, ReviewIn, csv, sizes_of, split_csv)

router = APIRouter(prefix="/api/shop", tags=["shop"])

COUPONS = {  # code -> (kind, value, cap, min_subtotal, description)
    "WELCOME10": ("percent", 10, 300, 499, "10% off up to ₹300 on orders above ₹499"),
    "FIT100": ("flat", 100, 100, 799, "₹100 off on orders above ₹799"),
}
SORTS = {"relevance", "newest", "price_asc", "price_desc", "rating", "discount", "fit"}


# ------------------------------------------------------------------ helpers
def _profile_dict(db: Session, user: User | None) -> dict | None:
    if not user:
        return None
    p = db.query(BodyProfile).filter(BodyProfile.user_id == user.id).first()
    if not p:
        return None
    return {k: getattr(p, k) for k in ("height_cm", "chest_cm", "waist_cm", "hip_cm", "shoulder_cm", "torso_cm", "arm_cm", "inseam_cm", "size")}


def _discount_pct(g: Garment) -> int:
    return round((1 - g.price / g.mrp) * 100) if g.mrp and g.mrp > g.price > 0 else 0


def _product(g: Garment, wish: set[int], profile: dict | None = None, occasion: str | None = None, detail: bool = False) -> dict:
    sizes = sizes_of(g)
    out = {
        "id": g.id, "name": g.name, "brand": g.brand, "category": g.category, "gender": g.gender,
        "price": g.price, "mrp": g.mrp or g.price, "discount_pct": _discount_pct(g),
        "rating": round(g.rating or 0, 1), "rating_count": g.rating_count or 0,
        "color_hex": g.color_hex, "color": color_name(g.color_hex) if g.color_hex else "",
        "image_url": f"/api/shop/products/{g.id}/image", "fabric": g.fabric, "fit_type": g.fit_type,
        "sizes_available": [s["size"] for s in sizes if s.get("stock", 0) > 0],
        "occasions": split_csv(g.occasions), "wishlisted": g.id in wish, "is_active": g.is_active,
        "created_at": g.created_at.isoformat() if g.created_at else None,
    }
    if profile:
        r = scoring.recommend_size(profile, sizes, g.category, g.fit_type, g.elasticity)
        out["fit_best"], out["fit_size"] = r["best_fit"], r["recommended"]
    if detail:
        out.update({"description": g.description, "tags": split_csv(g.tags), "elasticity": g.elasticity, "sizes": sizes})
    return out


def _wish_ids(db: Session, user: User | None) -> set[int]:
    if not user:
        return set()
    return {w.garment_id for w in db.query(WishlistItem.garment_id).filter(WishlistItem.user_id == user.id)}


def _get_active(db: Session, gid: int) -> Garment:
    g = db.get(Garment, gid)
    if not g or not g.is_active:
        raise HTTPException(404, "Product not found")
    return g


# ------------------------------------------------------------------ browse
@router.get("/facets")
def facets(db: Session = Depends(get_db)):
    rows = db.query(Garment).filter(Garment.is_active.is_(True)).all()
    cnt = lambda it: sorted(({"value": k, "count": v} for k, v in it.items()), key=lambda x: -x["count"])  # noqa: E731
    cats, brands, genders, colors, sizes, occ = {}, {}, {}, {}, {}, {}
    for g in rows:
        cats[g.category] = cats.get(g.category, 0) + 1
        if g.brand:
            brands[g.brand] = brands.get(g.brand, 0) + 1
        genders[g.gender] = genders.get(g.gender, 0) + 1
        if g.color_hex:
            n = color_name(g.color_hex)
            colors.setdefault(n, {"value": n, "hex": g.color_hex, "count": 0})["count"] += 1
        for s in sizes_of(g):
            sizes[s["size"]] = sizes.get(s["size"], 0) + 1
        for o in split_csv(g.occasions):
            occ[o] = occ.get(o, 0) + 1
    prices = [g.price for g in rows if g.price]
    return {"categories": cnt(cats), "brands": cnt(brands), "genders": cnt(genders), "colors": sorted(colors.values(), key=lambda c: -c["count"]),
            "sizes": list(sizes), "occasions": cnt(occ), "price": {"min": min(prices, default=0), "max": max(prices, default=0)},
            "coupons": [{"code": k, "description": v[4]} for k, v in COUPONS.items()]}


@router.get("/products")
def products(q: str = Query("", max_length=80), category: str = "", brand: str = "", gender: str = "", color: str = "",
             size: str = "", occasion: str = "", min_price: int = Query(0, ge=0), max_price: int = Query(0, ge=0),
             on_sale: bool = False, sort: str = "relevance", page: int = Query(1, ge=1), page_size: int = Query(24, ge=1, le=60),
             db: Session = Depends(get_db), user: User | None = Depends(optional_user)):
    if sort not in SORTS:
        raise HTTPException(422, f"sort must be one of {sorted(SORTS)}")
    query = db.query(Garment).filter(Garment.is_active.is_(True))
    multi = lambda s: [x.strip().lower() for x in s.split(",") if x.strip()]  # noqa: E731
    if q.strip():
        like = f"%{q.strip().lower()}%"
        query = query.filter(or_(func.lower(Garment.name).like(like), func.lower(Garment.brand).like(like),
                                 func.lower(Garment.category).like(like), func.lower(Garment.tags).like(like),
                                 func.lower(Garment.fabric).like(like)))
    if category:
        query = query.filter(Garment.category.in_(multi(category)))
    if brand:
        query = query.filter(func.lower(Garment.brand).in_(multi(brand)))
    if gender:
        g = multi(gender)
        query = query.filter(Garment.gender.in_(g + ["unisex"]))
    if min_price:
        query = query.filter(Garment.price >= min_price)
    if max_price:
        query = query.filter(Garment.price <= max_price)
    if on_sale:
        query = query.filter(Garment.mrp > Garment.price)
    rows = query.order_by(Garment.id.desc()).limit(1000).all()
    if color:
        cs = multi(color)
        rows = [g for g in rows if g.color_hex and color_name(g.color_hex) in cs]
    if size:
        ss = {s.upper() for s in size.split(",") if s.strip()}
        rows = [g for g in rows if any(s["size"].upper() in ss and s.get("stock", 0) > 0 for s in sizes_of(g))]
    if occasion:
        oc = set(multi(occasion))
        rows = [g for g in rows if oc & set(split_csv(g.occasions))]
    profile = _profile_dict(db, user)
    wish = _wish_ids(db, user)
    items = [_product(g, wish, profile) for g in rows]
    if sort == "price_asc":
        items.sort(key=lambda x: x["price"])
    elif sort == "price_desc":
        items.sort(key=lambda x: -x["price"])
    elif sort == "rating":
        items.sort(key=lambda x: (-x["rating"], -x["rating_count"]))
    elif sort == "discount":
        items.sort(key=lambda x: -x["discount_pct"])
    elif sort == "fit":
        items.sort(key=lambda x: -(x.get("fit_best") or -1))
    elif sort == "relevance":
        items.sort(key=lambda x: -(x["rating"] * min(x["rating_count"], 200) ** 0.5))
    total = len(items)
    pages = max(1, -(-total // page_size))
    return {"items": items[(page - 1) * page_size: page * page_size], "total": total, "page": page, "pages": pages,
            "has_profile": profile is not None}


@router.get("/products/{gid}")
def product_detail(gid: int, db: Session = Depends(get_db), user: User | None = Depends(optional_user)):
    g = _get_active(db, gid)
    out = _product(g, _wish_ids(db, user), _profile_dict(db, user), detail=True)
    dist = dict(db.query(Review.rating, func.count(Review.id)).filter(Review.garment_id == gid).group_by(Review.rating).all())
    out["rating_distribution"] = {str(i): int(dist.get(i, 0)) for i in range(1, 6)}
    return out


@router.get("/products/{gid}/image")
def product_image(gid: int, db: Session = Depends(get_db)):
    g = _get_active(db, gid)          # public: browsing needs no account
    p = storage.abs_path(g.image_path)
    if not p.exists():
        raise HTTPException(404, "Product image file is missing on disk")
    return FileResponse(p, headers={"Cache-Control": "public, max-age=3600"})


@router.get("/products/{gid}/similar")
def similar(gid: int, db: Session = Depends(get_db), user: User | None = Depends(optional_user)):
    g = _get_active(db, gid)
    rows = db.query(Garment).filter(Garment.is_active.is_(True), Garment.category == g.category, Garment.id != gid).limit(60).all()
    from ..recommender import harmony
    def score(o):  # noqa: E306
        h = harmony(g.color_hex, o.color_hex)[0] if g.color_hex and o.color_hex else 0.5
        return -(h - abs(o.price - g.price) / max(g.price, 1) * 0.4)
    rows.sort(key=score)
    wish = _wish_ids(db, user)
    return [_product(o, wish) for o in rows[:8]]


@router.get("/products/{gid}/fit")
def product_fit(gid: int, occasion: str = "", db: Session = Depends(get_db), user: User | None = Depends(optional_user)):
    """Fit Score per size + Style Score for an occasion + the 0.55/0.45 total (see app/scoring.py)."""
    g = _get_active(db, gid)
    if occasion and occasion not in scoring.OCCASIONS:
        raise HTTPException(422, f"occasion must be one of {sorted(scoring.OCCASIONS)}")
    sizes = sizes_of(g)
    vec = scoring.style_vector(g.category, g.color_hex, g.fabric, split_csv(g.tags))
    style = scoring.style_score(vec, occasion or None)
    out = {"login_required": user is None, "has_profile": False, "style": style, "style_axes": dict(zip(scoring.AXES, [round(v, 2) for v in vec])),
           "occasion": occasion or None, "sizes": [], "recommended": None, "fit": None, "total": style,
           "weights": {"fit": scoring.W_FIT, "style": scoring.W_STYLE}}
    profile = _profile_dict(db, user)
    if not profile:
        out["sizes"] = [{"size": s["size"], "stock": s.get("stock", 0), "fit": None, "label": "unknown", "details": {}} for s in sizes]
        return out
    r = scoring.recommend_size(profile, sizes, g.category, g.fit_type, g.elasticity)
    out.update(has_profile=True, sizes=r["sizes"], recommended=r["recommended"], fit=r["best_fit"], total=scoring.total_score(r["best_fit"], style))
    for s in out["sizes"]:
        s["total"] = scoring.total_score(s["fit"], style)
    return out


# ------------------------------------------------------------------ reviews
@router.get("/products/{gid}/reviews")
def reviews(gid: int, db: Session = Depends(get_db)):
    _get_active(db, gid)
    rows = db.query(Review).filter(Review.garment_id == gid).order_by(Review.id.desc()).limit(50).all()
    bought = {i[0] for i in db.query(Order.user_id).join(OrderItem, OrderItem.order_id == Order.id).filter(OrderItem.garment_id == gid)}
    return [{"id": r.id, "rating": r.rating, "title": r.title, "text": r.text, "author": (r.user.full_name or r.user.email.split("@")[0])[:30],
             "verified": r.user_id in bought, "created_at": r.created_at.isoformat()} for r in rows]


@router.post("/products/{gid}/reviews", status_code=201)
def add_review(gid: int, body: ReviewIn, db: Session = Depends(get_db), user: User = Depends(require("tryon:create"))):
    g = _get_active(db, gid)
    r = db.query(Review).filter(Review.garment_id == gid, Review.user_id == user.id).first()
    if r:
        r.rating, r.title, r.text = body.rating, body.title, body.text
    else:
        db.add(Review(user_id=user.id, garment_id=gid, rating=body.rating, title=body.title, text=body.text))
    db.flush()
    avg, n = db.query(func.avg(Review.rating), func.count(Review.id)).filter(Review.garment_id == gid).one()
    g.rating, g.rating_count = float(avg or 0), int(n or 0)
    db.commit()
    return {"rating": round(g.rating, 1), "rating_count": g.rating_count}


# ------------------------------------------------------------------ wishlist
@router.get("/wishlist")
def get_wishlist(db: Session = Depends(get_db), user: User = Depends(require("catalog:read"))):
    rows = db.query(WishlistItem).filter(WishlistItem.user_id == user.id).order_by(WishlistItem.id.desc()).all()
    profile = _profile_dict(db, user)
    return [_product(w.garment, {w.garment_id}, profile) for w in rows if w.garment and w.garment.is_active]


@router.put("/wishlist/{gid}", status_code=204)
def add_wish(gid: int, db: Session = Depends(get_db), user: User = Depends(require("catalog:read"))):
    _get_active(db, gid)
    if not db.query(WishlistItem).filter(WishlistItem.user_id == user.id, WishlistItem.garment_id == gid).first():
        db.add(WishlistItem(user_id=user.id, garment_id=gid))
        db.commit()


@router.delete("/wishlist/{gid}", status_code=204)
def remove_wish(gid: int, db: Session = Depends(get_db), user: User = Depends(require("catalog:read"))):
    db.query(WishlistItem).filter(WishlistItem.user_id == user.id, WishlistItem.garment_id == gid).delete()
    db.commit()


# ------------------------------------------------------------------ bag
def _stock(g: Garment, size: str) -> int:
    return next((s.get("stock", 0) for s in sizes_of(g) if s["size"] == size), -1)


def _coupon_discount(code: str, subtotal: int) -> tuple[int, str | None]:
    code = (code or "").strip().upper()
    if not code:
        return 0, None
    c = COUPONS.get(code)
    if not c:
        return 0, "Invalid coupon code"
    kind, value, cap, minimum, _ = c
    if subtotal < minimum:
        return 0, f"Add items worth ₹{minimum - subtotal} more to use {code}"
    return (min(subtotal * value // 100, cap) if kind == "percent" else min(value, subtotal)), None


def _bag(db: Session, user: User, coupon: str = "") -> dict:
    rows = db.query(CartItem).filter(CartItem.user_id == user.id).order_by(CartItem.id.desc()).all()
    items, subtotal, mrp_total = [], 0, 0
    for r in rows:
        g = r.garment
        if not g or not g.is_active:
            continue
        stock = _stock(g, r.size)
        line = g.price * r.qty
        subtotal += line
        mrp_total += (g.mrp or g.price) * r.qty
        items.append({"id": r.id, "garment_id": g.id, "name": g.name, "brand": g.brand, "category": g.category, "size": r.size, "qty": r.qty,
                      "price": g.price, "mrp": g.mrp or g.price, "line_total": line, "image_url": f"/api/shop/products/{g.id}/image",
                      "in_stock": stock >= r.qty, "stock": max(stock, 0), "color": color_name(g.color_hex) if g.color_hex else ""})
    s = get_settings()
    coupon_off, coupon_err = _coupon_discount(coupon, subtotal)
    shipping = 0 if (not items or subtotal - coupon_off >= s.free_shipping_over) else s.shipping_fee
    return {"items": items, "count": sum(i["qty"] for i in items), "subtotal": subtotal, "mrp_total": mrp_total, "savings": mrp_total - subtotal,
            "coupon": coupon.upper() if coupon and not coupon_err else "", "coupon_discount": coupon_off, "coupon_error": coupon_err,
            "shipping": shipping, "total": subtotal - coupon_off + shipping, "free_shipping_over": s.free_shipping_over}


@router.get("/bag")
def get_bag(coupon: str = "", db: Session = Depends(get_db), user: User = Depends(require("catalog:read"))):
    return _bag(db, user, coupon)


@router.post("/bag", status_code=201)
def add_to_bag(body: CartIn, db: Session = Depends(get_db), user: User = Depends(require("catalog:read"))):
    g = _get_active(db, body.garment_id)
    stock = _stock(g, body.size)
    if stock < 0:
        raise HTTPException(422, "Unknown size")
    row = db.query(CartItem).filter(CartItem.user_id == user.id, CartItem.garment_id == g.id, CartItem.size == body.size).first()
    qty = (row.qty if row else 0) + body.qty
    if qty > min(stock, 10):
        raise HTTPException(409, f"Only {stock} left in size {body.size}" if stock else f"Size {body.size} is out of stock")
    if row:
        row.qty = qty
    else:
        db.add(CartItem(user_id=user.id, garment_id=g.id, size=body.size, qty=qty))
    db.commit()
    return _bag(db, user)


@router.patch("/bag/{item_id}")
def update_bag(item_id: int, body: CartPatch, db: Session = Depends(get_db), user: User = Depends(require("catalog:read"))):
    row = db.query(CartItem).filter(CartItem.id == item_id, CartItem.user_id == user.id).first()
    if not row:
        raise HTTPException(404, "Item not in bag")
    stock = _stock(row.garment, row.size)
    if body.qty > min(stock, 10):
        raise HTTPException(409, f"Only {max(stock, 0)} left in size {row.size}")
    row.qty = body.qty
    db.commit()
    return _bag(db, user)


@router.delete("/bag/{item_id}")
def remove_from_bag(item_id: int, db: Session = Depends(get_db), user: User = Depends(require("catalog:read"))):
    db.query(CartItem).filter(CartItem.id == item_id, CartItem.user_id == user.id).delete()
    db.commit()
    return _bag(db, user)


# ------------------------------------------------------------------ checkout (DEMO: no payment is taken)
def _order_out(o: Order) -> dict:
    return {"id": o.id, "status": o.status, "subtotal": o.subtotal, "discount": o.discount, "shipping": o.shipping, "total": o.total,
            "coupon": o.coupon, "payment_method": o.payment_method, "address": json.loads(o.address or "{}"),
            "created_at": o.created_at.isoformat(),
            "items": [{"garment_id": i.garment_id, "name": i.name, "brand": i.brand, "size": i.size, "qty": i.qty, "price": i.price,
                       "image_url": f"/api/shop/products/{i.garment_id}/image"} for i in o.items]}


@router.post("/orders", status_code=201)
def place_order(body: OrderIn, db: Session = Depends(get_db), user: User = Depends(require("catalog:read"))):
    bag = _bag(db, user, body.coupon)
    if not bag["items"]:
        raise HTTPException(409, "Your bag is empty")
    if body.coupon and bag["coupon_error"]:
        raise HTTPException(422, bag["coupon_error"])
    rows = db.query(CartItem).filter(CartItem.user_id == user.id).all()
    for r in rows:                                               # re-check stock, then decrement
        stock = _stock(r.garment, r.size)
        if stock < r.qty:
            raise HTTPException(409, f"{r.garment.name} (size {r.size}) is no longer available in that quantity")
    order = Order(user_id=user.id, subtotal=bag["subtotal"], discount=bag["coupon_discount"], shipping=bag["shipping"], total=bag["total"],
                  coupon=bag["coupon"], payment_method=body.payment_method, address=body.address.model_dump_json())
    db.add(order)
    db.flush()
    for r in rows:
        g = r.garment
        sizes = sizes_of(g)
        for s in sizes:
            if s["size"] == r.size:
                s["stock"] = s.get("stock", 0) - r.qty
        g.sizes = json.dumps(sizes)
        db.add(OrderItem(order_id=order.id, garment_id=g.id, name=g.name, brand=g.brand, size=r.size, qty=r.qty, price=g.price))
        db.delete(r)
    db.commit()
    log_action(db, user.id, "order_placed", f"order={order.id} total={order.total}")
    return _order_out(order)


@router.get("/orders")
def my_orders(db: Session = Depends(get_db), user: User = Depends(require("catalog:read"))):
    return [_order_out(o) for o in db.query(Order).filter(Order.user_id == user.id).order_by(Order.id.desc()).limit(50).all()]


@router.get("/orders/{oid}")
def order_detail(oid: int, db: Session = Depends(get_db), user: User = Depends(require("catalog:read"))):
    o = db.get(Order, oid)
    if not o or o.user_id != user.id:
        raise HTTPException(404, "Order not found")
    return _order_out(o)


# ------------------------------------------------------------------ staff: edit product details
@router.put("/admin/products/{gid}")
def edit_product(gid: int, body: ProductIn, db: Session = Depends(get_db), user: User = Depends(require("catalog:write"))):
    g = db.get(Garment, gid)
    if not g:
        raise HTTPException(404, "Product not found")
    data = body.model_dump(exclude_unset=True)
    for k in ("name", "brand", "description", "price", "mrp", "gender", "fabric", "fit_type", "elasticity", "is_active"):
        if k in data and data[k] is not None:
            setattr(g, k, data[k])
    if "occasions" in data:
        g.occasions = csv(data["occasions"])
    if "tags" in data:
        g.tags = csv(data["tags"])
    if "sizes" in data and data["sizes"] is not None:
        g.sizes = json.dumps(data["sizes"])
    if g.mrp and g.price and g.mrp < g.price:
        g.mrp = g.price
    db.commit()
    log_action(db, user.id, "product_edit", f"id={gid}")
    return _product(g, set(), detail=True)
