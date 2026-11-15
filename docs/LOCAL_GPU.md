# Run open-source try-on models on your own GPU (RTX 3050)

Both services expose the same `POST /tryon` API, so the app only needs three lines in `.env`.
**Untested by the author** (no GPU in the build environment).

## 0. Check your card
`nvidia-smi` -> memory. 8 GB: CatVTON and FASHN VTON v1.5 should fit. 4-6 GB: try FASHN VTON (about 2 GB of weights) first.

## 1. Windows: use WSL2 (Ubuntu)
PowerShell (admin): `wsl --install -d Ubuntu`, reboot, then inside Ubuntu: `nvidia-smi` must show your GPU
(install the normal Windows NVIDIA driver; do not install a Linux driver inside WSL).
`sudo apt update && sudo apt install -y python3-venv git`

## 2a. FASHN VTON v1.5 (Apache-2.0, commercial use allowed, mask-free)
```
git clone https://github.com/fashn-AI/fashn-vton-1.5.git && cd fashn-vton-1.5
python3 -m venv .venv && source .venv/bin/activate
pip install -e . fastapi uvicorn python-multipart
python scripts/download_weights.py --weights-dir ./weights
cp /path/to/tryon/gpu_service/fashn_server.py .
uvicorn fashn_server:app --host 0.0.0.0 --port 9000
```
`.env`: `TRYON_ENGINE=fashn` and `TRYON_HTTP_URL=http://localhost:9000/tryon`

## 2b. CatVTON (CC BY-NC-SA, non-commercial; needs the app's pose+parsing mask)
```
git clone https://github.com/Zheng-Chong/CatVTON.git && cd CatVTON
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt fastapi uvicorn python-multipart
cp /path/to/tryon/gpu_service/server.py .
uvicorn server:app --host 0.0.0.0 --port 9000
```
`.env`: `TRYON_ENGINE=catvton`, `TRYON_HTTP_URL=http://localhost:9000/tryon`, `TRYON_STEPS=16`

## 3. Use it
Restart the app (`uvicorn app.main:app --reload` on Windows), open the Try on tab: the engine note should say the engine is AI.
Out-of-memory: close other GPU apps (browser video, games), lower `TRYON_STEPS` (CatVTON), or use FASHN VTON.
