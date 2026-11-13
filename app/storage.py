import io
import uuid
from pathlib import Path

from fastapi import HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from .config import get_settings

ALLOWED = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}


async def save_image(file: UploadFile, subdir: str) -> str:
    """Validate (size, real image decode, format) and store with a random name.
    Returns the path relative to storage_dir."""
    s = get_settings()
    data = await file.read(s.max_upload_mb * 1024 * 1024 + 1)
    if len(data) > s.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"Image larger than {s.max_upload_mb} MB")
    try:
        img = Image.open(io.BytesIO(data))
        fmt = img.format
        img.verify()
    except (UnidentifiedImageError, Exception):
        raise HTTPException(400, "File is not a valid image")
    if fmt not in ALLOWED:
        raise HTTPException(400, "Only JPEG, PNG or WEBP images are allowed")
    if img.width * img.height > 40_000_000:
        raise HTTPException(400, "Image resolution too large")
    rel = f"{subdir}/{uuid.uuid4().hex}{ALLOWED[fmt]}"
    (s.storage_dir / rel).write_bytes(data)
    return rel


def abs_path(rel: str) -> Path:
    return (get_settings().storage_dir / rel).resolve()


def remove(rel: str | None):
    if rel:
        try:
            abs_path(rel).unlink(missing_ok=True)
        except OSError:
            pass
