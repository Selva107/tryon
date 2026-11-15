"""Procedurally drawn product photos (transparent PNG, flat-lay style) for the demo catalog.

Real shops upload their own photos; these exist so the store, filters and the try-on all work out of the box.
Needs only Pillow + numpy.
"""
from __future__ import annotations

import colorsys
import math
import random

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

S = 1                       # supersampling (2 = smoother edges, 4x slower)
W, H = 800 * S, 900 * S     # canvas
CX = W // 2


def _hex(h):
    h = h.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _shade(rgb, f):
    return tuple(max(0, min(255, int(c * f))) for c in rgb)


def _pt(x, y):
    return (x * S, y * S)


def _poly(pts):
    return [_pt(x, y) for x, y in pts]


def _mirror(pts):
    return [(800 - x, y) for x, y in pts]


# ------------------------------------------------------------------ shapes (800 x 900 design units, centred at x=400)
def _top(sleeve="short", length=760, width=190, neck="crew", sleeve_len=None):
    """Returns (list of polygons, neck cut polygon, geometry dict)."""
    sh_y, arm_y, hem = 150, 330, length
    lx = 400 - width
    body = [(330, sh_y - 6), (lx + 20, sh_y + 14), (lx + 4, arm_y), (lx, hem), (800 - lx, hem), (800 - lx - 4, arm_y), (800 - lx - 20, sh_y + 14), (470, sh_y - 6)]
    polys = [body]
    if sleeve != "none":
        far = {"short": 120, "mid": 300, "long": 560}[sleeve] if sleeve_len is None else sleeve_len
        out_x = lx - {"short": 105, "mid": 140, "long": 170}[sleeve]
        l = [(lx + 20, sh_y + 14), (out_x + 20, sh_y + far - 35), (out_x + 105, sh_y + far + 10), (lx + 8, arm_y + 30)]
        polys += [l, _mirror(l)]
    if neck == "v":
        cut = [(340, sh_y - 8), (400, sh_y + 110), (460, sh_y - 8)]
    elif neck == "mandarin":
        cut = [(355, sh_y - 8), (400, sh_y + 52), (445, sh_y - 8)]
    else:
        cut = [(345, sh_y - 8), (360, sh_y + 40), (400, sh_y + 62), (440, sh_y + 40), (455, sh_y - 8)]
    return polys, cut, {"sh_y": sh_y, "arm_y": arm_y, "hem": hem, "lx": lx}


def _bottom(kind):
    top_y = 140
    spec = {"jeans": (178, 90, 760, 0.78), "trousers": (180, 95, 770, 0.8), "shorts": (190, 100, 420, 1.0), "leggings": (150, 70, 770, 0.68), "palazzo": (180, 175, 770, 1.0)}[kind]
    half, gap, bot, narrow = spec
    out_l, in_l = 400 - half, 400 - 8
    leg_out = 400 - half - (75 if kind == "palazzo" else 6) if kind != "leggings" else 400 - half + 14
    leg_in = 400 - gap if kind != "palazzo" else 400 - 22
    wb = (400 - half, top_y, 400 + half, top_y + 42)
    left = [(400 - half, top_y), (400 - 2, top_y), (400 - 2, top_y + 250), (leg_in, bot), (leg_out, bot), (400 - half - 4, top_y + 120)]
    if kind in ("jeans", "trousers", "leggings"):
        left = [(400 - half, top_y), (400 - 2, top_y), (400 - 6, top_y + 300), (leg_in + 10, bot), (leg_out + 20, bot), (400 - half - 4, top_y + 120)]
    right = _mirror(left)
    return [left, right], wb, {"top": top_y, "bot": bot, "half": half}


def _skirt():
    pts = [(400 - 135, 150), (400 + 135, 150), (400 + 330, 700), (400 - 330, 700)]
    return [pts]


def _dress(sleeve="none"):
    bodice = [(335, 120), (400 - 120, 150), (400 - 112, 340), (400 - 100, 370), (400 + 100, 370), (400 + 112, 340), (400 + 120, 150), (465, 120)]
    skirt = [(400 - 100, 360), (400 + 100, 360), (400 + 330, 880), (400 - 330, 880)]
    polys = [bodice, skirt]
    if sleeve == "short":
        l = [(400 - 120, 150), (400 - 215, 260), (400 - 150, 300), (400 - 112, 230)]
        polys += [l, _mirror(l)]
    cut = [(345, 118), (365, 170), (400, 190), (435, 170), (455, 118)]
    return polys, cut


# ------------------------------------------------------------------ fabric
def _pattern(rgb, pattern, accent, seed):
    rng = np.random.default_rng(seed)
    base = np.zeros((H, W, 3), dtype=np.float32)
    base[:] = rgb
    yy, xx = np.mgrid[0:H, 0:W]
    acc = np.array(_hex(accent) if isinstance(accent, str) else accent, dtype=np.float32)
    if pattern == "stripes":
        m = ((yy // (26 * S)) % 2 == 0)[..., None]
        base = np.where(m, base, base * 0.35 + acc * 0.65)
    elif pattern == "vstripes":
        m = ((xx // (14 * S)) % 5 == 0)[..., None]
        base = np.where(m, base * 0.3 + acc * 0.7, base)
    elif pattern == "checks":
        a = ((yy // (34 * S)) % 2 == 0)
        b = ((xx // (34 * S)) % 2 == 0)
        base = np.where((a ^ b)[..., None], base, base * 0.55 + acc * 0.45)
        base = np.where((((yy // (34 * S)) % 2 == 0) & ((xx // (34 * S)) % 2 == 0))[..., None], base * 0.85, base)
    elif pattern == "dots":
        d = np.hypot((xx % (46 * S)) - 23 * S, (yy % (46 * S)) - 23 * S) < 7 * S
        base = np.where(d[..., None], acc, base)
    elif pattern == "denim":
        tw = ((xx + yy) // (3 * S)) % 2
        base = base * (0.94 + 0.08 * tw[..., None])
    elif pattern == "floral":
        for _ in range(60):
            cx, cy, r = rng.integers(0, W), rng.integers(0, H), rng.integers(10 * S, 22 * S)
            m = np.hypot(xx - cx, yy - cy) < r
            base = np.where(m[..., None], acc * (0.8 + 0.4 * rng.random()), base)
            m2 = np.hypot(xx - cx, yy - cy) < r * 0.35
            base = np.where(m2[..., None], np.array([250, 225, 120], dtype=np.float32), base)
    noise = rng.normal(0, 3.2, (H // 2, W // 2, 1)).astype(np.float32)
    noise = np.repeat(np.repeat(noise, 2, 0), 2, 1)
    return Image.fromarray(np.clip(base + noise, 0, 255).astype(np.uint8), "RGB")


def _gradient(mask):
    """Soft 3D look: lighter in the middle, darker at the edges and below the shoulders."""
    xx = np.linspace(-1, 1, W)[None, :].repeat(H, 0)
    yy = np.linspace(0, 1, H)[:, None].repeat(W, 1)
    g = 1.0 - 0.10 * np.abs(xx) ** 2 - 0.10 * yy
    return Image.fromarray(np.clip(g * 255, 0, 255).astype(np.uint8), "L")


def render(kind: str, color: str = "#3a5a9a", pattern: str = "solid", accent: str = "#ffffff", *, sleeve: str | None = None,
           neck: str | None = None, seed: int = 1) -> Image.Image:
    """kind: tshirt shirt hoodie jacket blazer sweater blouse top dress kurta jeans trousers shorts leggings palazzo skirt"""
    rgb = _hex(color)
    mask = Image.new("L", (W, H), 0)
    md = ImageDraw.Draw(mask)
    detail = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dd = ImageDraw.Draw(detail)
    dark, light = _shade(rgb, 0.72) + (200,), _shade(rgb, 1.35) + (170,)
    line = (255, 255, 255, 120) if sum(rgb) < 380 else (0, 0, 0, 70)
    cut = None

    def stitch(p0, p1, dash=10):
        x0, y0 = _pt(*p0)
        x1, y1 = _pt(*p1)
        n = max(1, int(math.hypot(x1 - x0, y1 - y0) / (dash * S)))
        for i in range(n):
            a, b = i / n, (i + 0.5) / n
            dd.line([(x0 + (x1 - x0) * a, y0 + (y1 - y0) * a), (x0 + (x1 - x0) * b, y0 + (y1 - y0) * b)], fill=line, width=2 * S)

    def button(x, y, r=7):
        dd.ellipse([(x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S], fill=(245, 245, 240, 255), outline=(120, 120, 110, 255), width=S)
        dd.ellipse([(x - r / 3 - 2) * S, (y - 3) * S, (x - r / 3 + 1) * S, (y) * S], fill=(120, 120, 110, 255))

    if kind in ("tshirt", "shirt", "hoodie", "jacket", "blazer", "sweater", "blouse", "top", "kurta"):
        sl = sleeve or {"tshirt": "short", "shirt": "short", "blouse": "short", "top": "none", "kurta": "mid"}.get(kind, "long")
        nk = neck or {"tshirt": "crew", "shirt": "v", "kurta": "mandarin", "blazer": "v", "jacket": "v", "sweater": "crew", "hoodie": "crew"}.get(kind, "crew")
        length = {"kurta": 880, "hoodie": 770, "jacket": 740, "blazer": 780, "top": 650, "blouse": 700}.get(kind, 760)
        polys, cut, g = _top(sl, length, 195 if kind in ("hoodie", "jacket", "blazer") else 185, nk)
        for p in polys:
            md.polygon(_poly(p), fill=255)
        if kind == "hoodie":
            md.ellipse([_pt(300, 40)[0], _pt(300, 40)[1], _pt(500, 200)[0], _pt(500, 200)[1]], fill=255)
            cut = [(335, 150), (365, 215), (400, 230), (435, 215), (465, 150)]
        if kind == "kurta":
            md.polygon(_poly([(400 - 185, length - 30), (400 - 190, length), (400 - 150, length), (400 - 150, length - 30)]), fill=0)
        if cut:
            md.polygon(_poly(cut), fill=0)
        # --- details
        if kind in ("shirt", "kurta", "blazer", "jacket"):
            stitch((400, 160), (400, g["hem"] - 6), 8) if kind != "jacket" else None
        if kind == "shirt":
            for k in range(6):
                button(400, 230 + k * 85)
            dd.polygon(_poly([(330, 140), (400, 215), (372, 150)]), fill=_shade(rgb, 1.15) + (255,), outline=line)
            dd.polygon(_poly([(470, 140), (400, 215), (428, 150)]), fill=_shade(rgb, 1.15) + (255,), outline=line)
            dd.rectangle([_pt(450, 300)[0], _pt(450, 300)[1], _pt(520, 365)[0], _pt(520, 365)[1]], outline=line, width=2 * S)
        if kind == "kurta":
            for k in range(4):
                button(400, 215 + k * 70, 6)
            dd.line([_poly([(400 - 185, 760), (400 - 185, 880)])[0], _poly([(400 - 185, 760), (400 - 185, 880)])[1]], fill=line, width=2 * S)
        if kind == "hoodie":
            dd.polygon(_poly([(290, 520), (510, 520), (545, 650), (255, 650)]), fill=_shade(rgb, 0.88) + (255,), outline=line)
            dd.line(_poly([(375, 215), (368, 330)]), fill=(240, 240, 235, 255), width=5 * S)
            dd.line(_poly([(425, 215), (432, 330)]), fill=(240, 240, 235, 255), width=5 * S)
        if kind in ("jacket", "blazer"):
            dd.line(_poly([(400, 215 if kind == "jacket" else 260), (400, g["hem"])]), fill=(210, 210, 205, 255), width=4 * S)
            dd.polygon(_poly([(335, 140), (400, 300), (330, 330)]), fill=_shade(rgb, 1.12) + (255,), outline=line)
            dd.polygon(_poly([(465, 140), (400, 300), (470, 330)]), fill=_shade(rgb, 1.12) + (255,), outline=line)
            for x0 in (250, 480):
                dd.line(_poly([(x0, 520), (x0 + 70, 520)]), fill=line, width=3 * S)
        if kind in ("sweater", "tshirt", "top", "hoodie", "blouse"):
            dd.arc([_pt(345, 120)[0], _pt(345, 100)[1], _pt(455, 205)[0], _pt(455, 205)[1]], 0, 180, fill=_shade(rgb, 0.8) + (255,), width=7 * S) if kind in ("tshirt", "sweater", "top", "blouse") else None
        stitch((g["lx"] + 4, g["hem"] - 18), (800 - g["lx"] - 4, g["hem"] - 18), 9)
    elif kind == "dress":
        polys, cut = _dress("short" if (sleeve or "short") == "short" else "none")
        for p in polys:
            md.polygon(_poly(p), fill=255)
        md.polygon(_poly(cut), fill=0)
        dd.line(_poly([(300, 360), (500, 360)]), fill=dark, width=8 * S)
        for k in range(-5, 6):
            dd.line(_poly([(400 + k * 14, 380), (400 + k * 58, 870)]), fill=(0, 0, 0, 22), width=3 * S)
    elif kind == "skirt":
        for p in _skirt():
            md.polygon(_poly(p), fill=255)
        dd.rectangle([_pt(265, 150)[0], _pt(265, 150)[1], _pt(535, 185)[0], _pt(535, 185)[1]], fill=dark)
        for k in range(-6, 7):
            dd.line(_poly([(400 + k * 20, 190), (400 + k * 50, 695)]), fill=(0, 0, 0, 38), width=3 * S)
    else:
        polys, wb, g = _bottom(kind)
        for p in polys:
            md.polygon(_poly(p), fill=255)
        dd.rectangle([_pt(wb[0], wb[1])[0], _pt(wb[0], wb[1])[1], _pt(wb[2], wb[3])[0], _pt(wb[2], wb[3])[1]], fill=dark)
        for k in range(5):
            dd.rectangle([_pt(400 - 100 + k * 40, wb[1] - 2)[0], _pt(0, wb[1] - 2)[1], _pt(400 - 92 + k * 40, wb[3] + 14)[0], _pt(0, wb[3] + 14)[1]], fill=(0, 0, 0, 60))
        button(400, wb[1] + 21, 9)
        if kind in ("jeans", "trousers"):
            stitch((400 - g["half"] + 18, wb[3] + 8), (400 - 40, wb[3] + 150), 8)
            stitch((400 + g["half"] - 18, wb[3] + 8), (400 + 40, wb[3] + 150), 8)
            if kind == "trousers":
                for sx in (-1, 1):
                    stitch((400 + sx * 120, wb[3] + 60), (400 + sx * 150, g["bot"] - 10), 14)
        stitch((400, wb[3]), (400, wb[3] + 280), 9)

    # --- compose: fabric -> soft shading -> details -> contour
    tex = _pattern(rgb, pattern if pattern != "solid" else ("denim" if kind in ("jeans",) else "solid"), accent, seed)
    shade = _gradient(mask)
    tex = ImageChops.multiply(tex, Image.merge("RGB", (shade,) * 3).point(lambda v: 170 + v * 85 // 255))
    folds = Image.new("L", (W, H), 0)
    fd = ImageDraw.Draw(folds)
    rnd = random.Random(seed)
    for _ in range(7):
        x0 = rnd.randint(250, 550) * S
        fd.line([(x0, rnd.randint(250, 400) * S), (x0 + rnd.randint(-80, 80) * S, rnd.randint(600, 800) * S)], fill=rnd.randint(30, 70), width=rnd.randint(14, 30) * S)
    folds = folds.filter(ImageFilter.GaussianBlur(14 * S))
    tex = ImageChops.subtract(tex, Image.merge("RGB", (folds, folds, folds)).point(lambda v: v // 2))
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    out.paste(tex, (0, 0), mask)
    out = Image.alpha_composite(out, Image.composite(detail, Image.new("RGBA", (W, H), (0, 0, 0, 0)), mask))
    edge = ImageChops.subtract(mask, mask.filter(ImageFilter.MinFilter(5)))
    dark_edge = Image.new("RGBA", (W, H), _shade(rgb, 0.55) + (255,))
    out = Image.composite(dark_edge, out, edge.point(lambda v: v // 2))
    out.putalpha(mask.filter(ImageFilter.GaussianBlur(1.2)))
    bbox = out.getchannel("A").point(lambda v: 255 if v > 20 else 0).getbbox()
    out = out.crop(bbox)
    return out.resize((max(1, out.width // S), max(1, out.height // S)), Image.LANCZOS)
