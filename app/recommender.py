"""Outfit recommendation: colour theory + simple style rules. Pure Python (no FastAPI), easy to unit-test.

recommend(worn, catalog, occasion) -> palette, matching catalog garments, shoes, accessories, tips.
`worn` / `catalog` entries are dicts: {id, name, category, color (hex or None), image_url}.
"""
from __future__ import annotations

import colorsys

TOPS = {"shirt", "tshirt", "top", "blouse", "sweater", "hoodie"}
LAYERS = {"jacket", "blazer", "coat"}
FULL = {"dress", "gown", "saree", "kurta", "jumpsuit"}
BOTTOMS = {"pants", "jeans", "trousers", "shorts", "skirt", "leggings", "palazzo"}

FORMALITY = {"tshirt": 0, "hoodie": 0, "shorts": 0, "leggings": 0, "top": 1, "sweater": 1, "jeans": 1, "shirt": 2, "blouse": 2,
             "jacket": 2, "coat": 2, "dress": 2, "kurta": 2, "jumpsuit": 2, "pants": 2, "palazzo": 2, "skirt": 2,
             "blazer": 3, "trousers": 3, "saree": 3, "gown": 4}
OCCASION_LEVEL = {"casual": 0, "work": 3, "party": 3, "ethnic": 2, "sport": 0}

NAMED = {  # name -> hex
    "black": "#111111", "charcoal": "#36454f", "grey": "#8a8d91", "white": "#fafafa", "cream": "#f3ead7", "beige": "#d9c3a0", "tan": "#b98b5e",
    "brown": "#6b4423", "navy": "#1b2a49", "denim blue": "#4a6fa5", "sky blue": "#87ceeb", "teal": "#1f7a7a", "green": "#2e8b57", "olive": "#6b7a2f",
    "mint": "#a8e0c5", "yellow": "#f2c94c", "mustard": "#d6a21c", "orange": "#ee7d2b", "rust": "#b7410e", "red": "#c0392b", "maroon": "#6d1f2f",
    "aqua": "#6fb7bd", "periwinkle": "#7a76b8", "slate": "#5d6d7e", "pink": "#ef8fb0", "blush": "#f4c6c6", "purple": "#6b3fa0", "lavender": "#b9a6e0", "gold": "#c9a227", "silver": "#bfc3c7",
}


def _rgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def _hex(r: float, g: float, b: float) -> str:
    return "#%02x%02x%02x" % tuple(max(0, min(255, round(c * 255))) for c in (r, g, b))


def hsv(h: str) -> tuple[float, float, float]:
    """(hue degrees, saturation, value)"""
    hh, s, v = colorsys.rgb_to_hsv(*_rgb(h))
    return hh * 360, s, v


def is_neutral(h: str) -> bool:
    _, s, v = hsv(h)
    return s < 0.16 or v < 0.16


def color_name(h: str) -> str:
    r, g, b = _rgb(h)
    return min(NAMED, key=lambda n: sum((a - c) ** 2 for a, c in zip((r, g, b), _rgb(NAMED[n]))))


def hue_shift(h: str, deg: float, s_mul: float = 1.0, v_mul: float = 1.0) -> str:
    hh, s, v = colorsys.rgb_to_hsv(*_rgb(h))
    return _hex(*colorsys.hsv_to_rgb((hh + deg / 360) % 1, min(1, s * s_mul), min(1, v * v_mul)))


def harmony(a: str, b: str) -> tuple[float, str]:
    """Score 0..1 for wearing colour b with colour a, and a short reason."""
    na, nb = is_neutral(a), is_neutral(b)
    if na and nb:
        return 0.75, "neutrals always pair well"
    if na or nb:
        return 0.88, "a neutral lets the colour stand out"
    ha, sa, va = hsv(a)
    hb, sb, vb = hsv(b)
    d = abs(ha - hb) % 360
    d = min(d, 360 - d)
    bonus = 0.08 if abs(va - vb) >= 0.25 else 0.0
    if d <= 30:
        return min(1.0, 0.80 + bonus), "close shades (analogous) look calm and put-together"
    if d >= 150:
        return min(1.0, 0.82 + bonus), "complementary colours make each other pop"
    if 100 <= d <= 140:
        return min(1.0, 0.66 + bonus), "a triadic pairing: playful, works best when one is muted"
    return 0.40 + bonus, "these two may compete for attention"


def palette_for(colors: list[str]) -> list[dict]:
    """Colours that work with the outfit's main colour."""
    base = colors[0]
    out = []

    def add(h, role):
        if all(color_name(h) != p["name"] for p in out):
            out.append({"hex": h, "name": color_name(h), "role": role})

    if is_neutral(base):
        for n, r in (("white", "clean contrast"), ("navy", "safe neutral"), ("denim blue", "casual classic"), ("tan", "warm neutral"), ("olive", "earthy accent"), ("maroon", "rich accent")):
            add(NAMED[n], r)
    else:
        add(NAMED["white"], "clean neutral"); add(NAMED["navy"] if hsv(base)[2] > 0.4 else NAMED["beige"], "safe neutral")
        add(NAMED["black"] if hsv(base)[2] > 0.4 else NAMED["cream"], "contrast")
        add(hue_shift(base, 180, 0.8, 1.0), "complementary")
        add(hue_shift(base, 30, 0.7, 1.05), "analogous"); add(hue_shift(base, -30, 0.7, 1.05), "analogous")
        add(hue_shift(base, 0, 0.45, 1.25 if hsv(base)[2] < 0.7 else 0.7), "tone-on-tone")
    return out[:6]


def _warm(h: str) -> bool:
    hh = hsv(h)[0]
    return hh < 70 or hh > 330


def _level(cats: list[str], occasion: str | None) -> int:
    base = round(sum(FORMALITY.get(c, 1) for c in cats) / max(len(cats), 1))
    if occasion in OCCASION_LEVEL:
        return round((base + OCCASION_LEVEL[occasion] * 2) / 3) if occasion != "casual" else min(base, 1)
    return base


def _shoes(cats: list[str], level: int, occasion: str | None, base: str, bottom_color: str | None) -> list[dict]:
    dark = hsv(base)[2] < 0.4
    ethnic = occasion == "ethnic" or any(c in {"saree", "kurta"} for c in cats)
    neutral_shoe = ("#fafafa", "white") if (not is_neutral(base) or dark) else ("#111111", "black")
    out: list[dict] = []

    def add(name, hexv, reason):
        out.append({"name": name, "hex": hexv, "color": color_name(hexv), "reason": reason})

    if occasion == "sport":
        add("Running shoes", NAMED["white"], "light, supportive and match any active outfit")
    elif ethnic:
        add("Juttis / kolhapuris", NAMED["tan"] if level <= 2 else NAMED["gold"], "traditional footwear that keeps the focus on the outfit")
        add("Embellished flats or block heels", NAMED["gold"], "adds a festive touch")
    elif level >= 3:
        add("Oxfords / derbies or pointed pumps", NAMED["black"] if not is_neutral(base) or dark else NAMED["brown"], "formal outfits need polished leather")
        add("Loafers", NAMED["brown"], "a slightly softer smart option")
    elif level == 2:
        add("Loafers or ankle boots", NAMED["brown"], "smart-casual, pairs with most colours")
        add("Clean white sneakers", NAMED["white"], "keeps a smart outfit relaxed")
    else:
        add("Sneakers", neutral_shoe[0], "easy everyday choice")
        add("Slides or sandals", NAMED["tan"], "relaxed warm-weather option")
    return out[:3]


def _accessories(cats: list[str], level: int, occasion: str | None, base: str) -> list[dict]:
    metal = ("Gold", NAMED["gold"]) if _warm(base) or not is_neutral(base) and hsv(base)[0] < 70 else ("Silver", NAMED["silver"])
    ethnic = occasion == "ethnic" or any(c in {"saree", "kurta"} for c in cats)
    out: list[dict] = []

    def add(name, hexv, reason):
        out.append({"name": name, "hex": hexv, "color": color_name(hexv), "reason": reason})

    if ethnic:
        add("Jhumkas or statement earrings", NAMED["gold"], "classic with traditional wear")
        add("Bangles or a cuff", NAMED["gold"], "complements sleeves and saree borders")
        add("Potli bag or embroidered clutch", NAMED["maroon"], "small, festive and hands-free")
        if "saree" in cats or "kurta" in cats:
            add("Dupatta / stole in a contrast shade", hue_shift(base, 180, 0.6), "frames the outfit")
        return out[:5]
    if occasion == "sport":
        add("Sports watch", NAMED["black"], "durable and practical"); add("Cap", NAMED["grey"], "sun and sweat protection"); add("Gym bag", NAMED["charcoal"], "neutral and roomy")
        return out
    add(f"{metal[0]} watch", metal[1], "a metal tone chosen to suit your outfit colours")
    if any(c in BOTTOMS and c not in {"shorts", "leggings", "skirt"} for c in cats) or level >= 2:
        add("Leather belt", NAMED["brown"] if level <= 2 else NAMED["black"], "match the belt to your shoes")
    if level >= 3:
        add("Tie, pocket square or a slim necklace", hue_shift(base, 180, 0.5), "a small accent of the complementary colour")
        add("Structured bag", NAMED["black"], "keeps the look sharp")
    else:
        add("Sunglasses", NAMED["black"], "easy way to finish a casual look")
        add("Crossbody bag or backpack", NAMED["tan"], "neutral colour goes with everything")
        if level <= 1:
            add("Cap or beanie", NAMED["navy"], "casual layer for the head")
    if any(c in LAYERS for c in cats):
        add("Scarf", NAMED["cream"], "ties the layers together in cooler weather")
    return out[:5]


def _wanted_categories(worn_cats: list[str], level: int) -> tuple[list[str], str]:
    """Which catalog categories would complete the outfit."""
    have_top = any(c in TOPS or c in FULL for c in worn_cats)
    have_bottom = any(c in BOTTOMS or c in FULL for c in worn_cats)
    have_layer = any(c in LAYERS for c in worn_cats)
    if any(c in FULL for c in worn_cats):
        if "kurta" in worn_cats:
            return ["palazzo", "leggings", "trousers"], "bottoms for your kurta"
        return ["jacket", "blazer", "coat"], "a layer to go over it"
    if have_top and not have_bottom:
        wanted = ["trousers", "pants", "skirt"] if level >= 3 else ["trousers", "pants", "jeans", "skirt", "palazzo"] if level == 2 else ["jeans", "shorts", "leggings", "pants"]
        return wanted, "bottoms to complete it"
    if have_bottom and not have_top:
        return (["shirt", "blouse", "top", "tshirt"] if level >= 1 else ["tshirt", "hoodie", "top", "shirt"]), "a top to match"
    if have_top and have_bottom and not have_layer:
        return ["jacket", "blazer", "coat", "sweater"], "a layer for the finishing touch"
    return [], ""


def recommend(worn: list[dict], catalog: list[dict], occasion: str | None = None, limit: int = 6) -> dict:
    worn_cats = [w["category"] for w in worn]
    colors = [w["color"] for w in worn if w.get("color")] or ["#808080"]
    level = _level(worn_cats, occasion)
    wanted, why = _wanted_categories(worn_cats, level)
    worn_ids = {w["id"] for w in worn}
    cand = []
    for g in catalog:
        if g["id"] in worn_ids or g["category"] not in wanted:
            continue
        c = g.get("color")
        if c:
            scores = [harmony(col, c) for col in colors]
            sc = sum(s for s, _ in scores) / len(scores)
            reason = max(scores, key=lambda t: t[0])[1]
        else:
            sc, reason = 0.5, "fits the style"
        sc += 0.05 * (1 - abs(FORMALITY.get(g["category"], 1) - level) / 4)      # similar formality
        cand.append({**{k: g[k] for k in ("id", "name", "category", "image_url")}, "score": round(sc, 3), "reason": reason})
    cand.sort(key=lambda x: -x["score"])
    names = " + ".join(color_name(c) for c in colors[:2])
    level_name = ["casual", "relaxed", "smart-casual", "smart", "formal"][max(0, min(4, level))]
    tips = []
    if is_neutral(colors[0]):
        tips.append("Neutral base: add one accent colour (a bag, scarf or shoes) so the look has a focal point.")
    else:
        tips.append("Keep to one statement colour; let the rest of the outfit stay neutral or tone-on-tone.")
    tips.append("Match your belt to your shoes and your watch strap to your belt.")
    if level >= 3:
        tips.append("Formal looks work best with fitted shapes and polished shoes.")
    return {
        "summary": f"{names} · {level_name} look" + (f" · {why}" if why else ""),
        "level": level_name,
        "palette": palette_for(colors),
        "garments": cand[:limit],
        "shoes": _shoes(worn_cats, level, occasion, colors[0], colors[1] if len(colors) > 1 else None),
        "accessories": _accessories(worn_cats, level, occasion, colors[0]),
        "tips": tips,
    }


def dominant_color(img) -> str | None:
    """Main visible colour of a garment image (RGBA with transparent background, or RGB)."""
    from PIL import Image

    im = img.convert("RGBA")
    im.thumbnail((96, 96))
    data = im.get_flattened_data() if hasattr(im, "get_flattened_data") else im.getdata()
    px = [p for p in data if p[3] > 200]
    if len(px) < 20:
        return None
    sm = Image.new("RGB", (len(px), 1))
    sm.putdata([p[:3] for p in px])
    q = sm.quantize(colors=5, method=Image.Quantize.MEDIANCUT)
    pal = q.getpalette()[:15]
    counts = sorted(q.getcolors(), reverse=True)            # [(count, index)]
    best = None
    for n, idx in counts:
        r, g, b = pal[idx * 3:idx * 3 + 3]
        h, s, v = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
        if v > 0.97 and s < 0.05 and len(counts) > 1:        # leftover white background / highlights
            continue
        best = (r, g, b)
        break
    if best is None:
        r, g, b = pal[counts[0][1] * 3:counts[0][1] * 3 + 3]
        best = (r, g, b)
    return "#%02x%02x%02x" % best
