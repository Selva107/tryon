"""Self-hosted FASHN VTON v1.5 service (Apache-2.0, commercial use allowed). UNTESTED here: needs a GPU (or a very slow CPU).

Setup (on the machine with the GPU; WSL2 on Windows is easiest):
  git clone https://github.com/fashn-AI/fashn-vton-1.5.git && cd fashn-vton-1.5
  python -m venv .venv && source .venv/bin/activate && pip install -e . && pip install fastapi uvicorn python-multipart
  python scripts/download_weights.py --weights-dir ./weights        # ~2 GB (+244 MB human parser on first run)
  cp <this file> . && uvicorn fashn_server:app --host 0.0.0.0 --port 9000
Point the app at it:  TRYON_ENGINE=fashn  TRYON_HTTP_URL=http://<gpu-host>:9000/tryon  [TRYON_HTTP_KEY=...]
This model is mask-free: it does its own pose/parsing, so the app's mask is ignored.
API taken from the project README: TryOnPipeline(weights_dir=...)(person_image=, garment_image=, category="tops|bottoms|one-pieces").
"""
import io
import os

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import Response
from fashn_vton import TryOnPipeline
from PIL import Image

KEY = os.getenv("TRYON_HTTP_KEY", "")
CATEGORY = {"upper": "tops", "lower": "bottoms", "overall": "one-pieces"}
pipeline = TryOnPipeline(weights_dir=os.getenv("FASHN_WEIGHTS", "./weights"))
app = FastAPI()


@app.post("/tryon")
async def tryon(person: UploadFile = File(...), garment: UploadFile = File(...), mask: UploadFile | None = File(None),
                cloth_type: str = Form("upper"), steps: int = Form(16), authorization: str = Header("")):
    if KEY and authorization != f"Bearer {KEY}":
        raise HTTPException(401, "bad key")
    if cloth_type not in CATEGORY:
        raise HTTPException(400, "cloth_type")
    p = Image.open(io.BytesIO(await person.read())).convert("RGB")
    g = Image.open(io.BytesIO(await garment.read())).convert("RGB")
    result = pipeline(person_image=p, garment_image=g, category=CATEGORY[cloth_type])
    buf = io.BytesIO(); result.images[0].save(buf, "PNG")
    return Response(buf.getvalue(), media_type="image/png")
