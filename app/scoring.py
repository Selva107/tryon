"""Fit Score + Style Score, following the dual-scoring idea of the AR Smart Mirror paper:

    Fit   = 1 - sum_k alpha_k * |D_user,k - D_gar,k| / D_gar,k      (alpha normalised, 1.0 = perfect, < 0.6 = misfit)
    Style = cosine(occasion vector, garment style vector)           (formality, colour warmth, sheen, drape, boldness)
    Total = 0.55 * Fit + 0.45 * Style

Our additions (the paper leaves them open): a fabric elasticity coefficient kappa widens the tolerance, a garment
that is too BIG is penalised less than one that is too small, and 'relaxed' cuts forgive more than 'slim' cuts.
Pure Python, no web framework, so it is easy to test and reuse.
"""
from __future__ import annotations

import colorsys
import math

W_FIT, W_STYLE = 0.55, 0.45

TOP_CATS = {"shirt", "tshirt", "top", "blouse", "sweater", "hoodie", "jacket", "blazer", "coat"}
BOTTOM_CATS = {"pants", "jeans", "trousers", "shorts", "skirt", "leggings", "palazzo"}
FULL_CATS = {"dress", "gown", "saree", "kurta", "jumpsuit"}

# priority weights alpha_k per garment family (normalised over the dimensions that are known)
ALPHAS = {
    "top": {"shoulder": 0.30, "chest": 0.35, "waist": 0.15, "length": 0.20},
    "bottom": {"waist": 0.40, "hip": 0.35, "length": 0.25},
    "full": {"chest": 0.30, "waist": 0.25, "hip": 0.25, "length": 0.20},
}
LOOSE_PENALTY = {"slim": 0.8, "regular": 0.6, "relaxed": 0.3, "oversized": 0.15}   # garment bigger than the body
TIGHT_PENALTY = 1.0                                                                  # garment smaller than the body
TOLERANCE = 0.02                                                                     # +-2 % is "the same size"


def family(category: str) -> str:
    c = (category or "").lower()
    return "bottom" if c in BOTTOM_CATS else "full" if c in FULL_CATS else "top"


def user_dims(profile: dict, fam: str) -> dict:
    """Body dimensions in cm that we can compare with a size chart (missing ones are skipped)."""
    p = profile or {}
    d = {"shoulder": p.get("shoulder_cm"), "chest": p.get("chest_cm"), "waist": p.get("waist_cm"), "hip": p.get("hip_cm")}
    torso, inseam = p.get("torso_cm"), p.get("inseam_cm")
    if fam == "top" and torso:
        d["length"] = torso * 1.25                       # hem sits below the hips
    elif fam == "full" and p.get("height_cm"):
        d["length"] = p["height_cm"] * 0.62              # knee-ish length dress
    elif fam == "bottom" and inseam:
        d["length"] = inseam + 3
    return {k: v for k, v in d.items() if v}


def fit_score(profile: dict, chart: dict, category: str, fit_type: str = "regular", elasticity: float = 0.1) -> dict:
    fam = family(category)
    user = user_dims(profile, fam)
    alphas = {k: a for k, a in ALPHAS[fam].items() if k in user and chart.get(k)}
    if not alphas:
        return {"score": None, "details": {}, "note": "not enough measurements"}
    total_a = sum(alphas.values())
    loose = LOOSE_PENALTY.get(fit_type, 0.6)
    kappa = max(0.0, min(1.0, elasticity or 0))
    penalty, details = 0.0, {}
    for k, a in alphas.items():
        g, u = float(chart[k]), float(user[k])
        rel = (u - g) / g                                  # + = body bigger than the garment's target (too tight)
        slack = TOLERANCE + (kappa * 0.06 if rel > 0 else 0.0)      # stretch fabric forgives a tight fit a bit
        err = max(0.0, abs(rel) - slack)
        err *= TIGHT_PENALTY if rel > 0 else loose
        penalty += (a / total_a) * err * 4.0               # x4: 10 % too small costs ~0.4 on that dimension
        details[k] = {"user": round(u, 1), "garment": round(g, 1), "diff_pct": round(rel * 100, 1),
                      "verdict": "tight" if rel > slack else "loose" if rel < -0.06 else "ok"}
    return {"score": round(max(0.0, min(1.0, 1 - penalty)), 3), "details": details}


def fit_label(score: float | None) -> str:
    if score is None:
        return "unknown"
    return "perfect fit" if score >= 0.9 else "good fit" if score >= 0.8 else "okay" if score >= 0.6 else "poor fit"


def recommend_size(profile: dict, sizes: list[dict], category: str, fit_type="regular", elasticity=0.1) -> dict:
    rows = []
    for s in sizes:
        r = fit_score(profile, s.get("chart") or {}, category, fit_type, elasticity)
        rows.append({"size": s["size"], "stock": s.get("stock", 0), "fit": r["score"], "label": fit_label(r["score"]),
                     "details": r["details"]})
    scored = [r for r in rows if r["fit"] is not None]
    best = max((r for r in scored if r["stock"] > 0), key=lambda r: r["fit"], default=None)
    if best is None and scored:
        best = max(scored, key=lambda r: r["fit"])
    return {"sizes": rows, "recommended": best["size"] if best else None, "best_fit": best["fit"] if best else None}


# ---------------------------------------------------------------- style
AXES = ("formality", "warmth", "sheen", "drape", "boldness")
OCCASIONS = {
    "casual": (0.20, 0.50, 0.30, 0.30, 0.40),
    "work": (0.85, 0.40, 0.30, 0.40, 0.20),
    "party": (0.70, 0.60, 0.70, 0.60, 0.80),
    "wedding": (0.90, 0.70, 0.80, 0.80, 0.60),
    "ethnic": (0.75, 0.80, 0.70, 0.80, 0.70),
    "sport": (0.05, 0.50, 0.20, 0.20, 0.50),
}
CAT_FORMALITY = {"tshirt": .15, "hoodie": .1, "shorts": .1, "leggings": .1, "top": .35, "sweater": .4, "jeans": .3, "shirt": .55, "blouse": .6,
                 "jacket": .5, "coat": .65, "dress": .6, "kurta": .6, "jumpsuit": .55, "pants": .5, "palazzo": .55, "skirt": .5,
                 "blazer": .85, "trousers": .8, "saree": .85, "gown": .95}
CAT_DRAPE = {"saree": .9, "gown": .85, "dress": .7, "skirt": .6, "palazzo": .7, "kurta": .6, "blouse": .5, "jumpsuit": .5}
FABRIC_SHEEN = {"silk": .9, "satin": .9, "velvet": .7, "polyester": .5, "georgette": .6, "chiffon": .6, "cotton": .25, "linen": .2, "denim": .15, "wool": .2, "fleece": .1, "jersey": .25}
FABRIC_DRAPE = {"silk": .9, "chiffon": 1.0, "georgette": .9, "satin": .85, "linen": .55, "cotton": .4, "wool": .5, "velvet": .6, "denim": .1, "fleece": .3, "jersey": .45, "polyester": .5}


def _fabric_value(fabric: str, table: dict, default: float) -> float:
    f = (fabric or "").lower()
    hits = [v for k, v in table.items() if k in f]
    return sum(hits) / len(hits) if hits else default


def style_vector(category: str, color_hex: str | None, fabric: str = "", tags: list[str] | None = None) -> tuple:
    tags = {t.lower() for t in (tags or [])}
    cat = (category or "").lower()
    formality = CAT_FORMALITY.get(cat, .4)
    formality += 0.15 if tags & {"formal", "office", "tailored"} else 0
    formality -= 0.15 if tags & {"casual", "streetwear", "lounge"} else 0
    warmth, bold = 0.5, 0.3
    if color_hex and len(color_hex) == 7:
        r, g, b = (int(color_hex[i:i + 2], 16) / 255 for i in (1, 3, 5))
        h, s, v = colorsys.rgb_to_hsv(r, g, b)
        if s > 0.18 and v > 0.18:
            hue = h * 360
            warmth = 0.9 if (hue < 70 or hue > 330) else 0.15 if 170 < hue < 280 else 0.5
            bold = min(1.0, 0.25 + s * 0.8)
    bold += 0.2 if tags & {"printed", "embroidered", "party", "festive", "checked", "striped"} else 0
    formality += 0.0
    sheen = _fabric_value(fabric, FABRIC_SHEEN, 0.3)
    drape = max(_fabric_value(fabric, FABRIC_DRAPE, 0.4), CAT_DRAPE.get(cat, 0))
    clamp = lambda x: max(0.0, min(1.0, x))  # noqa: E731
    return tuple(clamp(x) for x in (formality, warmth, sheen, drape, bold))


def cosine(a, b) -> float:
    da, db = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (da * db) if da and db else 0.0


def style_score(vec: tuple, occasion: str | None) -> float | None:
    """Cosine similarity is high (0.8+) for most positive vectors, so stretch 0.7..1.0 onto 0..1."""
    if occasion not in OCCASIONS:
        return None
    return round(max(0.0, min(1.0, (cosine(vec, OCCASIONS[occasion]) - 0.70) / 0.30)), 3)


def total_score(fit: float | None, style: float | None) -> float | None:
    """0.55 fit + 0.45 style; if one of them is unknown the other carries the whole weight."""
    if fit is None and style is None:
        return None
    if style is None:
        return fit
    if fit is None:
        return style
    return round(W_FIT * fit + W_STYLE * style, 3)
