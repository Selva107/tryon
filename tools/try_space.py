"""Quick check that the free IDM-VTON Hugging Face Space works from your machine (no app, no database).
    pip install -r requirements-ai.txt
    python tools/try_space.py person.jpg garment.jpg result.jpg "Short Sleeve Round Neck T-shirt"
Set HF_TOKEN in the environment for a larger free quota. Takes ~30-90 s (queue + GPU)."""
import os
import sys

from gradio_client import Client, handle_file
from PIL import Image

person, garment, out = sys.argv[1:4]
desc = sys.argv[4] if len(sys.argv) > 4 else "a photo of a t-shirt"
tok = os.getenv("HF_TOKEN")
try:
    c = Client("yisol/IDM-VTON", **({"hf_token": tok} if tok else {}))
except TypeError:
    c = Client("yisol/IDM-VTON", **({"token": tok} if tok else {}))
with Image.open(person) as im:
    crop = abs(im.width / im.height - 0.75) > 0.05
r = c.predict(dict={"background": handle_file(person), "layers": [], "composite": None}, garm_img=handle_file(garment),
              garment_des=desc, is_checked=True, is_checked_crop=crop, denoise_steps=30, seed=42, api_name="/tryon")
Image.open(r[0] if isinstance(r, (list, tuple)) else r).convert("RGB").save(out); print("saved", out)
