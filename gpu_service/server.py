"""Self-hosted CatVTON service (UNTESTED here: needs an NVIDIA GPU, ~8 GB VRAM).

Setup (on a GPU machine):
  git clone https://github.com/Zheng-Chong/CatVTON && cd CatVTON && pip install -r requirements.txt
  pip install fastapi uvicorn python-multipart
  copy this file into the CatVTON folder, then:  uvicorn server:app --host 0.0.0.0 --port 9000
Point the app at it:  TRYON_ENGINE=catvton  TRYON_HTTP_URL=http://<gpu-host>:9000/tryon
CatVTON's repo API may change - adjust the imports below to match its app.py if needed.
"""
import io
import os

import torch
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import Response
from huggingface_hub import snapshot_download
from PIL import Image

from model.cloth_masker import AutoMasker            # from the CatVTON repo
from model.pipeline import CatVTONPipeline           # from the CatVTON repo
from utils import init_weight_dtype, resize_and_crop, resize_and_padding

KEY = os.getenv("TRYON_HTTP_KEY", "")
W, H = 768, 1024
repo = snapshot_download("zhengchong/CatVTON")
pipe = CatVTONPipeline(base_ckpt="booksforcharlie/stable-diffusion-inpainting", attn_ckpt=repo,
                       attn_ckpt_version="mix", weight_dtype=init_weight_dtype("bf16"),
                       use_tf32=True, device="cuda")
_masker = None


def get_masker():
    global _masker
    if _masker is None:
        _masker = AutoMasker(densepose_ckpt=os.path.join(repo, "DensePose"), schp_ckpt=os.path.join(repo, "SCHP"), device="cuda")
    return _masker
app = FastAPI()


@app.post("/tryon")
async def tryon(person: UploadFile = File(...), garment: UploadFile = File(...), mask: UploadFile | None = File(None), cloth_type: str = Form("upper"),
                steps: int = Form(16), authorization: str = Header("")):
    if KEY and authorization != f"Bearer {KEY}":
        raise HTTPException(401, "bad key")
    if cloth_type not in ("upper", "lower", "overall"):
        raise HTTPException(400, "cloth_type")
    p = resize_and_crop(Image.open(io.BytesIO(await person.read())).convert("RGB"), (W, H))
    g = resize_and_padding(Image.open(io.BytesIO(await garment.read())).convert("RGB"), (W, H))
    if mask is not None:                       # mask built by the main app (pose + human parsing): no DensePose/SCHP needed on the GPU box
        m = resize_and_crop(Image.open(io.BytesIO(await mask.read())).convert("L"), (W, H))
    else:
        m = get_masker()(p, cloth_type)["mask"]
    out = pipe(image=p, condition_image=g, mask=m, num_inference_steps=max(8, min(50, steps)),
               guidance_scale=2.5, generator=torch.Generator(device="cuda").manual_seed(42))[0]
    buf = io.BytesIO(); out.save(buf, "PNG")
    return Response(buf.getvalue(), media_type="image/png")
