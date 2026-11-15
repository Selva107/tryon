"""Person pre-processing for diffusion try-on (the IDM-VTON / CatVTON / VITON-HD recipe):

    person photo -> OpenPose-style keypoints -> human parsing (per-pixel body/clothing labels)
                 -> agnostic mask (the region the model must repaint) -> agnostic image

* Pose   : MediaPipe PoseLandmarker (CPU, no OpenPose install), converted to the OpenPose BODY-18 layout.
* Parsing: SegFormer clothes model `mattmdjaga/segformer_b2_clothes` (needs `transformers` + `torch`, ~100 MB, CPU ok).
* Mask   : pure numpy/OpenCV (testable without any model) - see agnostic_mask().
Models are downloaded on first use (needs internet); everything is lazy-imported so the app still starts without them.
"""
from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

log = logging.getLogger("tryon.parsing")

# ---- labels of mattmdjaga/segformer_b2_clothes ----
BG, HAT, HAIR, SUNGLASSES, UPPER, SKIRT, PANTS, DRESS, BELT, LSHOE, RSHOE, FACE, LLEG, RLEG, LARM, RARM, BAG, SCARF = range(18)
LABEL_NAMES = ["background", "hat", "hair", "sunglasses", "upper-clothes", "skirt", "pants", "dress", "belt", "left-shoe",
               "right-shoe", "face", "left-leg", "right-leg", "left-arm", "right-arm", "bag", "scarf"]

# OpenPose BODY-18 order and the MediaPipe indices they come from
OP_NAMES = ["nose", "neck", "r_sho", "r_elb", "r_wri", "l_sho", "l_elb", "l_wri", "r_hip", "r_knee", "r_ank", "l_hip", "l_knee", "l_ank", "r_eye", "l_eye", "r_ear", "l_ear"]
_MP = {0: 0, 2: 12, 3: 14, 4: 16, 5: 11, 6: 13, 7: 15, 8: 24, 9: 26, 10: 28, 11: 23, 12: 25, 13: 27, 14: 5, 15: 2, 16: 8, 17: 7}
LIMBS = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13), (1, 0), (0, 14), (14, 16), (0, 15), (15, 17)]
COLORS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0), (0, 255, 0), (0, 255, 85), (0, 255, 170),
          (0, 255, 255), (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255), (170, 0, 255), (255, 0, 255), (255, 0, 170)]
POSE_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"

_pose = None
_seg = None


# ------------------------------------------------------------------ pose
def detect_pose(img: Image.Image, model_dir: Path | None = None) -> dict | None:
    """-> {"keypoints": [[x, y, conf] x 18] in pixels, "names": OP_NAMES}  or None when no person is found."""
    global _pose
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision

    if _pose is None:
        path = Path(model_dir or ".") / "pose_landmarker_full.task"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(POSE_URL, path)
        _pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_path=str(path)), running_mode=vision.RunningMode.IMAGE, num_poses=1))
    rgb = np.ascontiguousarray(np.asarray(img.convert("RGB")))
    res = _pose.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not res.pose_landmarks:
        return None
    lm, (h, w) = res.pose_landmarks[0], rgb.shape[:2]
    kp = []
    for i in range(18):
        if i == 1:
            a, b = lm[11], lm[12]
            kp.append([(a.x + b.x) / 2 * w, (a.y + b.y) / 2 * h, min(a.visibility, b.visibility)])       # neck = mid shoulders
        else:
            p = lm[_MP[i]]
            kp.append([p.x * w, p.y * h, p.visibility])
    return {"keypoints": kp, "names": OP_NAMES}


def render_pose(pose: dict, size: tuple[int, int]) -> Image.Image:
    """OpenPose-style skeleton on black (the image a ControlNet / preview would use)."""
    w, h = size
    canvas = np.zeros((h, w, 3), np.uint8)
    kp = pose["keypoints"]
    for k, (a, b) in enumerate(LIMBS):
        if kp[a][2] > 0.3 and kp[b][2] > 0.3:
            cv2.line(canvas, (int(kp[a][0]), int(kp[a][1])), (int(kp[b][0]), int(kp[b][1])), COLORS[k % len(COLORS)], max(2, w // 120))
    for i, (x, y, c) in enumerate(kp):
        if c > 0.3:
            cv2.circle(canvas, (int(x), int(y)), max(3, w // 100), COLORS[i % len(COLORS)], -1)
    return Image.fromarray(canvas)


# ------------------------------------------------------------------ parsing
def parse_person(img: Image.Image) -> np.ndarray:
    """-> (H, W) uint8 label map (see LABEL_NAMES)."""
    global _seg
    import torch
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    if _seg is None:
        name = "mattmdjaga/segformer_b2_clothes"
        _seg = (AutoImageProcessor.from_pretrained(name), SegformerForSemanticSegmentation.from_pretrained(name).eval())
    proc, model = _seg
    rgb = img.convert("RGB")
    with torch.no_grad():
        logits = model(**proc(images=rgb, return_tensors="pt")).logits
        up = torch.nn.functional.interpolate(logits, size=rgb.size[::-1], mode="bilinear", align_corners=False)
    return up.argmax(1)[0].numpy().astype(np.uint8)


_PALETTE = np.array([[0, 0, 0], [128, 0, 0], [255, 165, 0], [0, 0, 128], [255, 0, 0], [0, 128, 0], [0, 0, 255], [255, 0, 255], [128, 128, 0],
                     [0, 128, 128], [64, 0, 128], [255, 220, 180], [200, 150, 100], [150, 100, 50], [255, 255, 0], [0, 255, 255], [90, 90, 90], [0, 255, 0]], np.uint8)


def colorize(parse: np.ndarray) -> Image.Image:
    return Image.fromarray(_PALETTE[np.clip(parse, 0, len(_PALETTE) - 1)])


# ------------------------------------------------------------------ agnostic mask
def _disk(mask: np.ndarray, x: float, y: float, r: float, val: int = 255) -> None:
    cv2.circle(mask, (int(x), int(y)), max(1, int(r)), val, -1)


def agnostic_mask(parse: np.ndarray, pose: dict | None, cloth_type: str = "upper", grow: float = 0.035) -> np.ndarray:
    """uint8 mask (255 = repaint). The model regenerates everything inside it and keeps everything outside.

    upper   : old top + both arms (so a long sleeve can become bare skin), neck/face/hair/hands/legs/shoes kept
    lower   : old trousers/skirt + legs, top/arms/shoes kept
    overall : top + bottom + dress + arms + legs
    `grow` = dilation as a fraction of the person's height, so loose cloth outside the old garment is also covered.
    """
    h, w = parse.shape
    is_ = lambda *ls: np.isin(parse, ls)  # noqa: E731
    if cloth_type == "lower":
        m = is_(PANTS, SKIRT, LLEG, RLEG, BELT)
    elif cloth_type == "overall":
        m = is_(UPPER, DRESS, PANTS, SKIRT, LLEG, RLEG, LARM, RARM, BELT, SCARF)
    else:
        m = is_(UPPER, DRESS, LARM, RARM, SCARF, BELT)
    m = m.astype(np.uint8) * 255

    person = np.isin(parse, [i for i in range(1, 18) if i not in (BAG,)])
    ys = np.where(person.any(1))[0]
    body_h = (ys[-1] - ys[0] + 1) if len(ys) else h
    k = pose["keypoints"] if pose else None
    ok = (lambda i: k is not None and k[i][2] > 0.3)

    if k is not None and cloth_type in ("upper", "overall"):
        # fill the torso between shoulders and hips so label gaps (straps, hands in front of the body) do not leave old cloth
        if ok(2) and ok(5) and ok(8) and ok(11):
            poly = np.array([k[2][:2], k[5][:2], k[11][:2], k[8][:2]], np.float32)
            cv2.fillPoly(m, [poly.astype(np.int32)], 255)
        # arms: thick limb strokes from shoulder to wrist (covers the old sleeve even where parsing is patchy)
        for a, b, c in ((2, 3, 4), (5, 6, 7)):
            if ok(a) and ok(b):
                cv2.line(m, tuple(map(int, k[a][:2])), tuple(map(int, k[b][:2])), 255, max(3, int(body_h * 0.06)))
            if ok(b) and ok(c):
                cv2.line(m, tuple(map(int, k[b][:2])), tuple(map(int, k[c][:2])), 255, max(3, int(body_h * 0.055)))
    if k is not None and cloth_type in ("lower", "overall") and ok(8) and ok(11):
        for hip, knee, ank in ((8, 9, 10), (11, 12, 13)):
            for a, b in ((hip, knee), (knee, ank)):
                if ok(a) and ok(b):
                    cv2.line(m, tuple(map(int, k[a][:2])), tuple(map(int, k[b][:2])), 255, max(3, int(body_h * 0.075)))

    r = max(1, int(body_h * grow))
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))

    # keep list: never repaint face / hair / hat / glasses / shoes / bag, and the hands (a disk beyond each wrist)
    keep = is_(FACE, HAIR, HAT, SUNGLASSES, LSHOE, RSHOE, BAG)
    if cloth_type == "upper":
        keep |= is_(PANTS, SKIRT, LLEG, RLEG)
    elif cloth_type == "lower":
        keep |= is_(UPPER, DRESS, LARM, RARM, SCARF)
    m[keep] = 0
    if k is not None and cloth_type in ("upper", "overall"):
        hand = np.zeros_like(m)
        for e, wr in ((3, 4), (6, 7)):
            if ok(e) and ok(wr):
                ex, ey, wx, wy = k[e][0], k[e][1], k[wr][0], k[wr][1]
                d = np.hypot(wx - ex, wy - ey) or 1
                _disk(hand, wx + (wx - ex) / d * body_h * 0.03, wy + (wy - ey) / d * body_h * 0.03, body_h * 0.045)
        m[(hand > 0) & ~is_(UPPER, DRESS)] = 0
    m[~person & (m > 0) & ~np.isin(parse, [BG])] = 0
    m = cv2.GaussianBlur(m, (0, 0), 1.2)
    return (m > 127).astype(np.uint8) * 255


def agnostic_image(img: Image.Image, mask: np.ndarray) -> Image.Image:
    a = np.asarray(img.convert("RGB")).copy()
    a[mask > 0] = 128
    return Image.fromarray(a)


def preprocess(img: Image.Image, cloth_type: str = "upper", model_dir: Path | None = None) -> dict:
    """Run the whole recipe. Returns PIL images + data; raises if a model cannot be loaded."""
    img = img.convert("RGB")
    pose = detect_pose(img, model_dir)
    parse = parse_person(img)
    mask = agnostic_mask(parse, pose, cloth_type)
    return {"pose": pose, "pose_img": render_pose(pose, img.size) if pose else None, "parse": parse, "parse_img": colorize(parse),
            "mask": Image.fromarray(mask), "agnostic": agnostic_image(img, mask)}
