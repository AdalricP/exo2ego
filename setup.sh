#!/usr/bin/env bash
# =============================================================================
# exo2ego environment setup.
# VGGT and Depth-Anything-V2 are source installs (not on PyPI). This script
# clones them into third_party/ and downloads the monocular depth checkpoint.
#
# Run from repo root:  bash setup.sh
# Designed for a CUDA box (RunPod RTX4090). On a CPU-only machine the heavy
# models won't run, but the clone + pip install still succeed for code wiring.
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TP="$ROOT/third_party"
mkdir -p "$TP" "$ROOT/checkpoints"

echo "==> Installing Python requirements"
pip install -r "$ROOT/requirements.txt"

# --- VGGT ---------------------------------------------------------------------
if [ ! -d "$TP/vggt" ]; then
  echo "==> Cloning VGGT"
  git clone --depth 1 https://github.com/facebookresearch/vggt "$TP/vggt"
fi
echo "==> Installing VGGT (editable)"
pip install -e "$TP/vggt"

# --- Depth-Anything-V2 --------------------------------------------------------
if [ ! -d "$TP/Depth-Anything-V2" ]; then
  echo "==> Cloning Depth-Anything-V2"
  git clone --depth 1 https://github.com/DepthAnything/Depth-Anything-V2 "$TP/Depth-Anything-V2"
fi
# Not a pip package; we add it to PYTHONPATH at runtime (see src/reconstruct.py).
echo "==> Installing Depth-Anything-V2 runtime deps"
pip install -r "$TP/Depth-Anything-V2/requirements.txt" || true

# Download the small (vits) checkpoint by default — fast, low VRAM.
# Override with: DA_ENCODER=vitl bash setup.sh
DA_ENCODER="${DA_ENCODER:-vits}"
CKPT="$ROOT/checkpoints/depth_anything_v2_${DA_ENCODER}.pth"
if [ ! -f "$CKPT" ]; then
  echo "==> Downloading Depth-Anything-V2 checkpoint ($DA_ENCODER)"
  python - "$DA_ENCODER" "$CKPT" <<'PY'
import sys
from huggingface_hub import hf_hub_download
enc, dst = sys.argv[1], sys.argv[2]
repo = {"vits":"depth-anything/Depth-Anything-V2-Small",
        "vitb":"depth-anything/Depth-Anything-V2-Base",
        "vitl":"depth-anything/Depth-Anything-V2-Large"}[enc]
p = hf_hub_download(repo_id=repo, filename=f"depth_anything_v2_{enc}.pth")
import shutil; shutil.copy(p, dst)
print("checkpoint at", dst)
PY
fi

echo ""
echo "==> Setup complete."
echo "    VGGT:            $TP/vggt"
echo "    Depth-Anything:  $TP/Depth-Anything-V2  (checkpoint: $CKPT)"
echo "    VGGT-1B weights download automatically from HuggingFace on first run."
