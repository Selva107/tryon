"""
Offline dataset preprocessing for the existing Virtual Try-On app.

Input:
  dataset/input/person/
  dataset/input/clothing/
Optional binary masks (white = unwanted pixels):
  dataset/masks/person/<same-stem>.png
  dataset/masks/clothing/<same-stem>.png

The script never overwrites source images. Hanger/accessory masks should be
reviewed before use: automatic object detection can accidentally mask fabric.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# Reuse the garment cutout already present in this project.
from app.engine import cutout_garment

EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def load_mask(mask_path: Path | None, size: tuple[int, int]) -> np.ndarray:
    """Load optional white=remove mask, resized with nearest-neighbour."""
    if mask_path is None or not mask_path.exists():
        return np.zeros((size[1], size[0]), dtype=np.uint8)
    with Image.open(mask_path) as im:
        mask = im.convert("L").resize(size, Image.Resampling.NEAREST)
    return np.where(np.asarray(mask) > 127, 255, 0).astype(np.uint8)


def inpaint_masked(image: Image.Image, mask: np.ndarray) -> Image.Image:
    if not np.any(mask):
        return image
    rgb = np.asarray(image.convert("RGB"))
    # Slight dilation catches hanger edges; review mask to avoid eating fabric.
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    result = cv2.inpaint(rgb, mask, 3, cv2.INPAINT_TELEA)
    return Image.fromarray(result)


def anonymize_faces(image: Image.Image) -> Image.Image:
    """Blur detected faces. This is anonymization, not face removal."""
    rgb = np.asarray(image.convert("RGB")).copy()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        return image.convert("RGB")
    faces = detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )
    for x, y, w, h in faces:
        roi = rgb[y:y+h, x:x+w]
        # Blur with a kernel proportional to face size.
        k = max(15, (min(w, h) // 3) | 1)
        if k % 2 == 0:
            k += 1
        rgb[y:y+h, x:x+w] = cv2.GaussianBlur(roi, (k, k), 0)
    return Image.fromarray(rgb)


def remove_bg_rgba(image: Image.Image) -> Image.Image:
    """Optional rembg background removal. Install rembg[cpu] to enable."""
    try:
        from rembg import new_session, remove
    except ImportError as exc:
        raise RuntimeError(
            "Background removal requested but rembg is not installed. "
            "Install it with: pip install 'rembg[cpu]'"
        ) from exc
    # A session is created per call here for a simple CLI; production batching
    # can cache a session and pass it to remove().
    session = new_session("isnet-general-use")
    result = remove(image.convert("RGB"), session=session)
    return result.convert("RGBA")


def process_person(path: Path, mask_dir: Path, out_dir: Path,
                   remove_background: bool) -> None:
    image = load_rgb(path)
    mask = load_mask(mask_dir / f"{path.stem}.png", image.size)
    image = inpaint_masked(image, mask)
    image = anonymize_faces(image)

    if remove_background:
        rgba = remove_bg_rgba(image)
        # Person input to most VTON pipelines should remain RGB. Composite
        # transparent pixels on a neutral background rather than saving alpha.
        bg = Image.new("RGBA", rgba.size, (245, 245, 245, 255))
        image = Image.alpha_composite(bg, rgba).convert("RGB")
    out_dir.mkdir(parents=True, exist_ok=True)
    image.save(out_dir / f"{path.stem}.jpg", quality=95)


def process_clothing(path: Path, mask_dir: Path, out_dir: Path) -> None:
    image = load_rgb(path)
    mask = load_mask(mask_dir / f"{path.stem}.png", image.size)
    # Hanger mask is applied BEFORE background removal. Supply a reviewed mask
    # for each image containing a hanger; inpainting cannot recover hidden fabric.
    image = inpaint_masked(image, mask)
    cutout = cutout_garment(image)
    out_dir.mkdir(parents=True, exist_ok=True)
    cutout.save(out_dir / f"{path.stem}.png", "PNG")


def images(folder: Path):
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTS)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("dataset/input"))
    parser.add_argument("--masks", type=Path, default=Path("dataset/masks"))
    parser.add_argument("--output", type=Path, default=Path("dataset/cleaned"))
    parser.add_argument(
        "--remove-person-background", action="store_true",
        help="Optional; composites the cutout onto a neutral background."
    )
    args = parser.parse_args()

    person_in = args.input / "person"
    cloth_in = args.input / "clothing"
    person_masks = args.masks / "person"
    cloth_masks = args.masks / "clothing"

    person_out = args.output / "person"
    cloth_out = args.output / "clothing"

    person_files = images(person_in)
    cloth_files = images(cloth_in)

    for p in person_files:
        try:
            process_person(p, person_masks, person_out,
                           args.remove_person_background)
            print(f"[PERSON OK] {p.name}")
        except Exception as exc:
            print(f"[PERSON ERROR] {p.name}: {exc}")

    for p in cloth_files:
        try:
            process_clothing(p, cloth_masks, cloth_out)
            print(f"[CLOTHING OK] {p.name}")
        except Exception as exc:
            print(f"[CLOTHING ERROR] {p.name}: {exc}")

    print(f"Finished. Person={len(person_files)}, clothing={len(cloth_files)}")
    print(f"Cleaned dataset: {args.output.resolve()}")


if __name__ == "__main__":
    main()
