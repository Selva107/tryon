"""Run the configured try-on engine on Dress Code test pairs (UNVERIFIED against the real dataset layout).

Dress Code (aimagelab/dress-code) is NOT freely downloadable: request access with the authors' license form,
then unzip it to e.g. ./DressCode. Layout expected (per category folder dresses | lower_body | upper_body):
    <root>/<cat>/images/NNNNNN_0.jpg (person)  NNNNNN_1.jpg (garment)   and   <root>/<cat>/test_pairs_paired.txt
Usage:  python tools/dresscode_eval.py ./DressCode upper_body --n 20 --out ./dc_out   (set TRYON_ENGINE etc. first)
Outputs side-by-side [person | garment | result] images for eyeballing fit; add FID/SSIM yourself if needed.
Note: the dataset is for TRAINING/EVALUATING diffusion models (use the CatVTON / IDM-VTON repos' train scripts on a GPU);
it does not change the in-browser fitting, which is geometric and needs no training.
"""
import argparse
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.engine import get_engine  # noqa: E402

CAT = {"upper_body": "shirt", "lower_body": "jeans", "dresses": "dress"}

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("category", choices=CAT); ap.add_argument("--n", type=int, default=10); ap.add_argument("--out", default="dc_out")
a = ap.parse_args()
base = Path(a.root) / a.category
pairs = [l.split()[:2] for l in (base / "test_pairs_paired.txt").read_text().splitlines() if l.strip()][: a.n]
Path(a.out).mkdir(exist_ok=True)
eng = get_engine()
for person, garment in pairs:
    pp, gp = base / "images" / person, base / "images" / garment
    res = eng.run(str(pp), str(gp), CAT[a.category])
    P, G = Image.open(pp).convert("RGB"), Image.open(gp).convert("RGB")
    h = 512
    parts = [im.resize((int(im.width * h / im.height), h)) for im in (P, G, res)]
    sheet = Image.new("RGB", (sum(p.width for p in parts), h), "white"); x = 0
    for p in parts:
        sheet.paste(p, (x, 0)); x += p.width
    sheet.save(Path(a.out) / f"{Path(person).stem}.jpg"); print("saved", person)
