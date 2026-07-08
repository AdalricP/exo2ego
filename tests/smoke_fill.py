"""
Smoke test for the gap-fill hard composite (needs cv2; no GPU / no SDXL download).
Validates the core invariant the spec requires: geometry-true (known) pixels are
NEVER altered, while hole pixels do get filled. Uses the OpenCV fallback fill path.

Run (inside the venv):  python tests/smoke_fill.py
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
from src.fill import _fill_opencv, hard_composite, _feather

PASS, FAIL = 0, 0
def check(name, cond):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  PASS  {name}")
    else: FAIL += 1; print(f"  FAIL  {name}")

print("== fill / hard-composite smoke test ==")

# synthetic render: a gradient image; punch a rectangular hole in the middle
H, W = 96, 128
yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
render = np.stack([(xx*2 % 256), (yy*2 % 256), np.full((H, W), 120)], -1).astype(np.uint8)
render = render[None]  # [1,H,W,3]
mask = np.zeros((1, H, W), np.uint8)
mask[0, 30:70, 40:90] = 255  # hole

# 1. inward feather: alpha is exactly 0 on known pixels
alpha = _feather(mask[0], feather_px=5)
known = mask[0] == 0
check("feather alpha == 0 on every known pixel", float(alpha[known].max()) == 0.0)
check("feather alpha > 0 somewhere inside the hole", float(alpha[mask[0] > 0].max()) > 0.5)

# 2. hard composite preserves known pixels exactly, even with wild generated content
gen = np.random.default_rng(0).integers(0, 255, render.shape[1:], dtype=np.uint8)
comp = hard_composite(render[0], gen, mask[0], feather_px=5)
check("hard composite leaves known pixels byte-identical",
      int(np.abs(comp.astype(int) - render[0].astype(int))[known].max()) == 0)
check("hard composite changed hole interior", int(np.abs(comp.astype(int) -
      render[0].astype(int))[mask[0] > 0].max()) > 0)

# 3. full opencv fill path: holes filled, known untouched
filled = _fill_opencv(render.copy(), mask.copy(), 'out', 12.0, save=False)
diff = np.abs(filled.astype(int) - render.astype(int))
check("fill path: 0 change to known region", int(diff[mask == 0].max()) == 0)
check("fill path: hole pixels become non-black", bool(((filled[mask > 0]).sum() > 0)))

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
