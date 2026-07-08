#!/usr/bin/env python3
"""Diffusion-fill the EXISTING rendered ego frames by offloading to the RunPod /fill
endpoint in SMALL CHUNKS (the RunPod/Cloudflare proxy caps a request at ~100s, and the
pipeline is pre-warmed server-side, so each chunk is inference-only and fast).

Writes out/ego.mp4 (filled) + out/ego_filled.mp4.
Usage: python scripts_fill_remote.py [--chunk N] [--steps S] [--frames F]"""
import os, sys, glob, time, argparse
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.remote import remote_fill, remote_available
from src.utils import write_video

ap = argparse.ArgumentParser()
ap.add_argument('--chunk', type=int, default=2)
ap.add_argument('--steps', type=int, default=20)
ap.add_argument('--frames', type=int, default=None)
args = ap.parse_args()

assert remote_available('fill', timeout=40), "remote /fill not available (set EXO2EGO_REMOTE_URL)"

rgb_paths = sorted(glob.glob('out/ego/rgb_*.png'))
mask_paths = sorted(glob.glob('out/ego/mask_*.png'))
if args.frames:
    rgb_paths, mask_paths = rgb_paths[:args.frames], mask_paths[:args.frames]
rgb = np.stack([cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in rgb_paths])
masks = np.stack([cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in mask_paths])
T = len(rgb)
print(f"filling {T} frames @ {rgb.shape[2]}x{rgb.shape[1]}, mean holes "
      f"{float((masks>0).mean())*100:.1f}%, chunk={args.chunk}, steps={args.steps}", flush=True)

out = np.zeros_like(rgb)
t0 = time.time()
for s in range(0, T, args.chunk):
    e = min(s + args.chunk, T)
    for attempt in range(3):
        try:
            ct = time.time()
            filled = remote_fill(rgb[s:e], masks[s:e], steps=args.steps, timeout=110)
            out[s:e] = filled
            print(f"  frames {s:2d}-{e-1:2d}  {time.time()-ct:5.1f}s  "
                  f"[{e}/{T}]  elapsed {time.time()-t0:5.0f}s", flush=True)
            break
        except Exception as ex:
            print(f"  frames {s}-{e-1} attempt {attempt+1} failed: {ex}", flush=True)
            if attempt == 2:
                print("  -> keeping raw render for this chunk", flush=True)
                out[s:e] = rgb[s:e]
            time.sleep(3)

write_video(out, 'out/ego.mp4', fps=12.0)
write_video(out, 'out/ego_filled.mp4', fps=12.0)
print(f"DONE in {time.time()-t0:.0f}s -> out/ego.mp4 + out/ego_filled.mp4", flush=True)
