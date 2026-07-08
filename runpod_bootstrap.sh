#!/usr/bin/env bash
# =============================================================================
# exo2ego — one-shot bootstrap for a RunPod CUDA box.
# Run ON the pod (PyTorch template) from the repo root:
#     bash runpod_bootstrap.sh
# It installs everything for the REAL path (VGGT multi-view + gsplat) on top of the
# pod's preinstalled CUDA torch, then prints the commands to reconstruct + view.
# Idempotent: safe to re-run.
# =============================================================================
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TP="$ROOT/third_party"; mkdir -p "$TP" "$ROOT/checkpoints"

echo "==> [1/7] CUDA check"
if ! command -v nvidia-smi >/dev/null; then
  echo "!! nvidia-smi not found — are you on a GPU pod? Aborting."; exit 1
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python - <<'PY'
import torch
assert torch.cuda.is_available(), "torch can't see CUDA — use a PyTorch GPU template."
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "|", torch.cuda.get_device_name(0))
PY

echo "==> [2/7] system deps (ffmpeg, libgl for opencv)"
apt-get update -qq && apt-get install -y -qq git ffmpeg libgl1 libglib2.0-0 >/dev/null 2>&1 || \
  echo "  (apt failed/!root — fine if libs already present)"

echo "==> [3/7] python deps (NOT torch/numpy — keep the pod's CUDA-matched builds)"
pip install -q scipy opencv-python Pillow imageio imageio-ffmpeg tqdm pyyaml \
  huggingface-hub h5py transformers einops diffusers accelerate safetensors \
  rerun-sdk viser gradio fastapi uvicorn

echo "==> [4/7] gsplat (compiles a CUDA extension — can take several minutes)"
# devel images ship nvcc but don't export it; gsplat's build needs CUDA_HOME + nvcc on PATH
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
echo "  using nvcc: $(command -v nvcc || echo MISSING)"
pip install -q ninja
pip install -q gsplat || { echo "!! gsplat build failed — see notes in RUNPOD.md"; exit 1; }

echo "==> [5/7] VGGT (feed-forward multi-view reconstruction)"
[ -d "$TP/vggt" ] || git clone --depth 1 https://github.com/facebookresearch/vggt "$TP/vggt"
pip install -q -e "$TP/vggt"

echo "==> [6/7] Depth-Anything-V2 (+ small checkpoint, monocular fallback)"
[ -d "$TP/Depth-Anything-V2" ] || \
  git clone --depth 1 https://github.com/DepthAnything/Depth-Anything-V2 "$TP/Depth-Anything-V2"
CKPT="$ROOT/checkpoints/depth_anything_v2_vits.pth"
[ -f "$CKPT" ] || python - "$CKPT" <<'PY'
import sys, shutil
from huggingface_hub import hf_hub_download
p = hf_hub_download(repo_id="depth-anything/Depth-Anything-V2-Small",
                   filename="depth_anything_v2_vits.pth")
shutil.copy(p, sys.argv[1]); print("checkpoint ->", sys.argv[1])
PY

echo "==> [7/7] verify imports (only the offload essentials are fatal)"
python - <<'PY'
import torch, gsplat, cv2, fastapi, uvicorn
from vggt.models.vggt import VGGT
print("OK essentials: torch+cuda, gsplat, vggt, fastapi all import")
print("CUDA device:", torch.cuda.get_device_name(0))
# optional extras — broken versions here must NOT abort bootstrap (e.g. diffusers vs torch.xpu)
for m in ("viser", "rerun", "diffusers"):
    try:
        __import__(m); print(f"  optional {m}: ok")
    except Exception as e:
        print(f"  optional {m}: unavailable ({type(e).__name__}) — skipped")
PY

cat <<EOF

============================================================================
 exo2ego is ready on this GPU box. Next:

 # 1) get a real multi-view scene from EgoExOR exo views (no license):
 python data_egoexor.py --h5 miss_4.h5 --start 200 --num 24
 # VGGT will reconstruct on the exo cameras (CUDA), gsplat will render:
 python run.py --mode upload --input data/exo.mp4 --method vggt \\
     --render-backend gsplat --no-spawn

 # 2) OFFLOAD MODE — keep the GUI on your Mac, run only VGGT + gsplat here.
 #    Start the compute server on the pod (expose port 8000 in the pod config):
 EXO2EGO_REMOTE_PORT=8000 python remote_server.py     # bind 0.0.0.0 on :8000
 #    Then on your MAC:
 #      export EXO2EGO_REMOTE_URL=https://<POD_ID>-8000.proxy.runpod.net
 #      ./gui          # the header shows 🟢 connected; auto offloads VGGT + gsplat

 # 3) or run everything on the pod: interactive scene + placeable camera:
 EXO2EGO_HOST=0.0.0.0 python viewer.py --host 0.0.0.0 --port 8080
 #   -> open https://<POD_ID>-8080.proxy.runpod.net
 # or the full web app:  EXO2EGO_HOST=0.0.0.0 python app.py  (-> -7860 proxy)

 See RUNPOD.md for the pod setup (template, ports) + troubleshooting.
============================================================================
EOF
