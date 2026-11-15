"""Try-on engines.

BaseEngine.run(person_path, garment_path, category, hq, adjust) -> PIL.Image

* OverlayEngine  - built-in, CPU-only. Cuts the garment out of its background
                   (flood fill from the corners, fully opaque result), locates the
                   neck/shoulders (MediaPipe pose -> OpenCV face detector ->
                   proportional heuristic) and blends the garment on top.
* HttpEngine     - forwards to an external diffusion / VITON-style model service.

`adjust` = {"scale": 1.0, "dx": 0.0, "dy": 0.0}: manual fine-tuning from the UI
(scale multiplies garment width; dx/dy shift by a fraction of the photo size).
"""
import io

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .config import get_settings

MAX_SIDE = 1024
LONG_GARMENTS = {"dress", "saree", "kurta", "gown", "coat"}


class BaseEngine:
    def run(self, person_path: str, garment_path: str, category: str, hq: bool = False,
            adjust: dict | None = None) -> Image.Image:
        raise NotImplementedError


# ---------- helpers ----------
def _load(path: str) -> Image.Image:
    img = Image.open(path)
    img.load()
    return img


def _fit(img: Image.Image, max_side: int = MAX_SIDE) -> Image.Image:
    w, h = img.size
    s = max(w, h)
    if s > max_side:
        k = max_side / s
        img = img.resize((int(w * k), int(h * k)), Image.LANCZOS)
    return img


def _grabcut_alpha(rgb: Image.Image):
    """Foreground mask (uint8 0/255, same size as `rgb`) via GrabCut, or None.

    Seeds: image border = background; corner flood-fill with a *floating* range
    (follows soft gradients / vignettes / shadows) = probably background; centre = foreground.
    Needs opencv-python-headless; returns None when unavailable or implausible."""
    try:
        import cv2
    except Exception:
        return None
    try:
        arr = np.array(rgb)
        h, w = arr.shape[:2]
        k = 640 / max(h, w)
        small = cv2.resize(arr, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA) if k < 1 else arr
        bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
        sh, sw = bgr.shape[:2]
        mask = np.full((sh, sw), cv2.GC_PR_FGD, np.uint8)
        ff = np.zeros((sh + 2, sw + 2), np.uint8)
        for seed in [(0, 0), (sw - 1, 0), (0, sh - 1), (sw - 1, sh - 1)]:
            if ff[seed[1] + 1, seed[0] + 1] == 0:
                cv2.floodFill(bgr, ff, seed, (0, 0, 0), loDiff=(5, 5, 5), upDiff=(5, 5, 5),
                              flags=4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8))
        mask[ff[1:-1, 1:-1] == 255] = cv2.GC_PR_BGD
        b = max(2, int(0.03 * min(sh, sw)))
        mask[:b, :] = mask[-b:, :] = cv2.GC_BGD
        mask[:, :b] = mask[:, -b:] = cv2.GC_BGD
        mask[int(sh * 0.35):int(sh * 0.65), int(sw * 0.4):int(sw * 0.6)] = cv2.GC_FGD
        cv2.grabCut(bgr, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
        fg = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        if n <= 1:
            return None
        fg = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
        if not 0.03 < fg.mean() < 0.95:
            return None
        alpha = cv2.resize(fg * 255, (w, h), interpolation=cv2.INTER_LINEAR)
        alpha = _defringe(arr, alpha, cv2)
        alpha = cv2.erode(alpha, np.ones((3, 3), np.uint8))
        return cv2.GaussianBlur(alpha, (0, 0), 1.0)
    except Exception:
        return None


def _defringe(arr, alpha, cv2):
    """Drop pale, desaturated pixels hugging the edge of a coloured garment (background halo)."""
    sat = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)[..., 1].astype(np.float32) / 255
    solid = (alpha > 128).astype(np.uint8)
    inner = cv2.erode(solid, np.ones((15, 15), np.uint8))
    if inner.sum() < 100:
        return alpha
    sg = float(np.median(sat[inner > 0]))
    if sg < 0.12:  # grey / white garment: fringe and fabric look alike, leave it
        return alpha
    band = (solid > 0) & (cv2.erode(solid, np.ones((9, 9), np.uint8)) == 0)
    alpha = alpha.copy()
    alpha[band & (sat < sg * 0.35)] = 0
    return alpha


def cutout_garment(img: Image.Image) -> Image.Image:
    """Return an RGBA garment with the background removed.

    Uses the image's own transparency if it has any; otherwise flood-fills the
    background from the corners. Everything not reached by the fill is garment
    and is made FULLY opaque (no see-through fabric)."""
    img = _fit(img.convert("RGBA"), 1000)
    a = np.array(img)
    if (a[..., 3] < 250).mean() > 0.02:  # real transparency supplied
        out = Image.fromarray(a, "RGBA")
    else:
        rgb = img.convert("RGB")
        gc = _grabcut_alpha(rgb)
        if gc is not None:
            a[..., 3] = gc
            out = Image.fromarray(a, "RGBA")
            bbox = out.getchannel("A").point(lambda v: 255 if v > 20 else 0).getbbox()
            return out.crop(bbox) if bbox else out
        w, h = rgb.size
        corners = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]
        ref = np.median(np.array([rgb.getpixel(c) for c in corners], dtype=np.float32), axis=0)
        marker = (1, 254, 3)
        work = rgb.copy()
        for c in corners:
            px = np.array(work.getpixel(c), dtype=np.float32)
            if np.linalg.norm(px - ref) < 40 and work.getpixel(c) != marker:
                ImageDraw.floodfill(work, c, marker, thresh=40)
        bg = (np.array(work) == marker).all(axis=2)
        alpha = Image.fromarray(np.where(bg, 0, 255).astype(np.uint8))
        alpha = alpha.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(1.0))
        a[..., 3] = np.array(alpha)
        out = Image.fromarray(a, "RGBA")
    bbox = out.getchannel("A").point(lambda v: 255 if v > 20 else 0).getbbox()
    return out.crop(bbox) if bbox else out


def _detect_face(person: Image.Image):
    """(x, y, w, h) of the largest face, or None. Needs opencv-python-headless."""
    try:
        import cv2
    except Exception:
        return None
    try:
        gray = cv2.cvtColor(np.array(person.convert("RGB")), cv2.COLOR_RGB2GRAY)
        casc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if casc.empty():
            return None
        m = max(40, person.width // 12)
        faces = casc.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(m, m))
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        return int(x), int(y), int(w), int(h)
    except Exception:
        return None


def _anchor(person: Image.Image, category: str):
    """Return (centre_x, top_y, garment_width) in person-image pixels."""
    w, h = person.size
    long_g = category in LONG_GARMENTS
    # 1) MediaPipe pose (optional, most accurate)
    try:
        import mediapipe as mp

        with mp.solutions.pose.Pose(static_image_mode=True) as pose:
            res = pose.process(np.array(person.convert("RGB")))
        if res.pose_landmarks:
            lm = res.pose_landmarks.landmark
            sx0, sx1 = sorted([lm[11].x, lm[12].x])
            sw = (sx1 - sx0) * w
            sy = (lm[11].y + lm[12].y) / 2 * h
            return (sx0 + sx1) / 2 * w, sy - sw * 0.22, sw * (1.55 if long_g else 1.45)
    except Exception:
        pass
    # 2) face detector: collar sits just under the chin, shoulders ~3.3x face width
    face = _detect_face(person)
    if face:
        x, y, fw, fh = face
        return x + fw / 2, y + fh * 0.98, fw * (3.8 if long_g else 3.3)
    # 3) heuristic for a centred photo (use the UI sliders to fine-tune)
    full_body = h / w > 1.45
    return w / 2, h * (0.17 if full_body else 0.36), w * (0.54 if full_body else 0.80)


class OverlayEngine(BaseEngine):
    def run(self, person_path, garment_path, category, hq=False, adjust=None):
        adjust = adjust or {}
        scale = float(adjust.get("scale", 1.0))
        dx, dy = float(adjust.get("dx", 0.0)), float(adjust.get("dy", 0.0))

        person = _fit(_load(person_path).convert("RGB"), 1400 if hq else MAX_SIDE)
        garment = cutout_garment(_load(garment_path))
        cx, top, gw_target = _anchor(person, category.lower())
        try:                                                  # real body size from pose keypoints when available (the guess above can be far too big)
            from . import parsing

            pose = parsing.detect_pose(person, get_settings().storage_dir / "models")
            kp = pose["keypoints"] if pose else None
            if kp and kp[2][2] > 0.4 and kp[5][2] > 0.4 and cloth_type(category) != "lower":
                sw = abs(kp[2][0] - kp[5][0])
                cx, top, gw_target = (kp[2][0] + kp[5][0]) / 2, min(kp[2][1], kp[5][1]) - sw * 0.12, sw * 1.55
            elif kp and kp[8][2] > 0.4 and kp[11][2] > 0.4 and cloth_type(category) == "lower":
                hw = abs(kp[8][0] - kp[11][0])
                cx, top, gw_target = (kp[8][0] + kp[11][0]) / 2, min(kp[8][1], kp[11][1]) - hw * 0.2, hw * 2.3
        except Exception:  # noqa: BLE001
            pass

        gw_target = max(gw_target * scale, 20)
        k = gw_target / garment.width
        g = garment.resize((max(1, int(garment.width * k)), max(1, int(garment.height * k))), Image.LANCZOS)

        px = int(cx + dx * person.width - g.width / 2)
        py = int(top + dy * person.height)

        out = person.copy()
        out.paste(g.convert("RGB"), (px, py), g.getchannel("A"))  # works even if partly off-canvas
        return out


_LOWER = {"jeans", "trousers", "pants", "pant", "chinos", "joggers", "cargo", "cargos", "shorts", "skirt", "leggings", "palazzo", "bottom", "bottoms", "track pants", "capri"}
_OVERALL = {"dress", "kurta", "saree"}


def cloth_type(category: str) -> str:
    """Map our category to the CatVTON cloth_type (mask-based, no pose/parsing network needed)."""
    c = (category or "").lower()
    return "lower" if c in _LOWER else "overall" if c in _OVERALL else "upper"


def make_mask(person_path: str, category: str):
    """Our own agnostic mask (pose + human parsing). Returns a PIL 'L' image (255 = repaint) or None if unavailable."""
    if not get_settings().tryon_custom_mask or get_settings().tryon_engine == "fashn":   # FASHN VTON is mask-free
        return None
    try:
        from . import parsing

        img = _load(person_path)
        pose = parsing.detect_pose(img, get_settings().storage_dir / "models")
        mask = parsing.agnostic_mask(parsing.parse_person(img), pose, cloth_type(category))
        return Image.fromarray(mask) if mask.any() else None
    except Exception:  # noqa: BLE001  (models missing / offline / no person) -> the engine uses its own auto-mask
        import logging

        logging.getLogger("tryon.engine").warning("custom mask unavailable, using the engine's auto-mask", exc_info=True)
        return None


class HttpEngine(BaseEngine):
    """POSTs person+garment to an external model service that returns an image."""

    def run(self, person_path, garment_path, category, hq=False, adjust=None):
        import httpx

        s = get_settings()
        mask = make_mask(person_path, category)
        mbuf = io.BytesIO()
        if mask is not None:
            mask.save(mbuf, "PNG")
        with open(person_path, "rb") as p, open(garment_path, "rb") as g:
            r = httpx.post(
                s.tryon_http_url,
                headers={"Authorization": f"Bearer {s.tryon_http_key}"} if s.tryon_http_key else {},
                files={"person": p, "garment": g, **({"mask": ("mask.png", mbuf.getvalue(), "image/png")} if mask is not None else {})},
                data={"category": category, "hq": str(hq).lower(),
                      "cloth_type": cloth_type(category),          # CatVTON: upper | lower | overall
                      "steps": str(int(s.tryon_steps) + (8 if hq else 0))},
                timeout=180,
            )
        r.raise_for_status()
        return Image.open(io.BytesIO(r.content)).convert("RGB")


class HFSpaceEngine(BaseEngine):
    """Photorealistic try-on through a Hugging Face Space (default: yisol/IDM-VTON, ZeroGPU).

    No local GPU needed. Uses the Space's public `/tryon` endpoint via gradio_client, so it can
    be slow (queue + ~30-90 s) and is rate-limited for anonymous users; set HF_TOKEN for a
    higher quota. IDM-VTON is trained on UPPER-BODY garments (shirts, tops, jackets, kurtas);
    dresses / sarees work much less well.
    """

    def run(self, person_path, garment_path, category, hq=False, adjust=None):
        import time

        from gradio_client import Client, handle_file

        s = get_settings()
        kwargs = {"hf_token": s.hf_token} if s.hf_token else {}
        desc = ((adjust or {}).get("description") or "").strip() or f"a photo of a {category}"
        with Image.open(person_path) as _im:                # the Space wants 3:4; crop only when the photo is not already ~3:4
            crop = abs(_im.width / _im.height - 0.75) > 0.05
        orig_person = person_path
        mask = make_mask(person_path, category)
        tmp = None
        if mask is not None:                       # pre-fit person + mask to the 768x1024 the Space works at, then hand over our own mask
            import tempfile

            P = _load(person_path)
            P = P.resize((768, 1024), Image.LANCZOS)
            M = mask.resize((768, 1024), Image.NEAREST)
            rgba = Image.merge("RGBA", (M, M, M, M))             # white + opaque where we want repainting, transparent elsewhere
            tmp = tempfile.mkdtemp()
            person_path = f"{tmp}/person.png"; P.save(person_path)
            layer_path = f"{tmp}/mask.png"; rgba.save(layer_path)
            crop = False
        last = None
        for attempt in range(3):
            try:
                try:
                    client = Client(s.tryon_hf_space, **kwargs)
                except TypeError:  # newer gradio_client renamed hf_token -> token
                    client = Client(s.tryon_hf_space, **({"token": s.hf_token} if s.hf_token else {}))
                result = client.predict(
                    dict={"background": handle_file(person_path), "layers": [handle_file(layer_path)] if mask is not None else [], "composite": None},
                    garm_img=handle_file(garment_path),
                    garment_des=desc,
                    is_checked=mask is None,        # True = the Space auto-generates the mask; False = use ours
                    is_checked_crop=crop,   # auto-crop/resize to 3:4 when needed
                    denoise_steps=int(s.hf_denoise_steps) + (10 if hq else 0),
                    seed=42,
                    api_name="/tryon",
                )
                if isinstance(result, (list, tuple)):
                    result = result[0]          # first output = the try-on image (path on disk)
                return Image.open(result).convert("RGB")
            except Exception as e:  # noqa: BLE001  (queue full, quota, timeout...)
                last = e
                if "quota" in str(e).lower():       # retrying cannot help: tell the user what to do
                    raise RuntimeError(
                        "Hugging Face ZeroGPU daily quota used up (" + str(e)[:160] + "). Fix: put a free HF token in .env as HF_TOKEN=hf_... "
                        "(more quota, and a PRO account gets ~8x), wait for the reset, or run CatVTON on your own GPU (gpu_service/) with TRYON_ENGINE=catvton.") from e
                if mask is not None:               # our custom mask was rejected / failed -> retry at once with the Space's own auto-mask
                    import logging

                    logging.getLogger("tryon.engine").warning("custom mask call failed (%s); retrying with auto-mask", str(e)[:200])
                    mask, person_path = None, orig_person
                    with Image.open(person_path) as _im:
                        crop = abs(_im.width / _im.height - 0.75) > 0.05
                    continue
                time.sleep(3 * (attempt + 1))
        raise RuntimeError(f"AI try-on service failed: {str(last)[:300]}")


class FallbackEngine(BaseEngine):
    """Try the AI engine first; if it is down / out of quota, still give the user a result."""

    def __init__(self, primary: BaseEngine, backup: BaseEngine):
        self.primary, self.backup = primary, backup

    def run(self, person_path, garment_path, category, hq=False, adjust=None):
        import logging

        try:
            return self.primary.run(person_path, garment_path, category, hq=hq, adjust=adjust)
        except Exception as e:  # noqa: BLE001
            logging.getLogger("tryon.engine").exception("AI engine failed, using overlay fallback")
            img = self.backup.run(person_path, garment_path, category, hq=hq, adjust=adjust)
            img.info["fallback"] = str(e)[:300]          # the job records this so the user is told it is NOT the AI result
            return img


def get_engine() -> BaseEngine:
    s = get_settings()
    if s.tryon_engine == "http" and s.tryon_http_url:
        primary: BaseEngine = HttpEngine()
    elif s.tryon_engine in ("catvton", "fashn") and s.tryon_http_url:
        primary = HttpEngine()      # run gpu_service/ (CatVTON) and point TRYON_HTTP_URL at it
    elif s.tryon_engine == "hf":
        primary = HFSpaceEngine()
    else:
        return OverlayEngine()
    return FallbackEngine(primary, OverlayEngine()) if s.tryon_fallback else primary
