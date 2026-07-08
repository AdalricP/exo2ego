#!/usr/bin/env python3
"""SDXL img2img-refine the gsplat ego render (out/ego/rgb_*.png) via the RunPod /refine
endpoint, in chunks. Saves out/ego_refined.mp4. With --preview, refines a few frames at
several strengths into /tmp/refine_sweep.png so we can pick the strength first."""
import os, sys, glob, time, argparse
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.remote import remote_refine, remote_available
from src.utils import write_video

ap = argparse.ArgumentParser()
ap.add_argument('--strength', type=float, default=0.45)
ap.add_argument('--steps', type=int, default=30)
ap.add_argument('--chunk', type=int, default=4)
ap.add_argument('--frames', type=int, default=None)
ap.add_argument('--preview', action='store_true')
ap.add_argument('--prompt', default="first-person POV inside a bike repair shop, a person's "
                "hands working on a bicycle wheel, tools and bikes in the background, "
                "photorealistic, natural lighting, sharp focus, high detail")
args = ap.parse_args()
assert remote_available('fill', timeout=40), "remote pod not available"

paths = sorted(glob.glob('out/ego/rgb_*.png'))
if args.frames:
    paths = paths[:args.frames]
rgb = np.stack([cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in paths])
T, H, W = rgb.shape[:3]
lab = lambda im, t: cv2.putText(cv2.cvtColor(im, cv2.COLOR_RGB2BGR).copy(), t, (6, 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

if args.preview:
    idxs = [10, 24, 38]
    src = rgb[idxs]
    rows = []
    for s in (0.30, 0.45, 0.60):
        out = remote_refine(src, strength=s, steps=args.steps, prompt=args.prompt, timeout=110)
        rows.append(np.hstack([lab(src[0], f'in')] + [lab(out[i], f's={s}') for i in range(len(idxs))]))
    cv2.imwrite('/tmp/refine_sweep.png', np.vstack(rows))
    print("wrote /tmp/refine_sweep.png")
    sys.exit(0)

print(f"refining {T} frames @ {W}x{H}, strength={args.strength}, chunk={args.chunk}", flush=True)
out = np.zeros_like(rgb)
t0 = time.time()
for s in range(0, T, args.chunk):
    e = min(s + args.chunk, T)
    ct = time.time()
    out[s:e] = remote_refine(rgb[s:e], strength=args.strength, steps=args.steps,
                             prompt=args.prompt, timeout=110)
    print(f"  frames {s:2d}-{e-1:2d}  {time.time()-ct:5.1f}s  [{e}/{T}]", flush=True)
write_video([cv2.cvtColor(f, cv2.COLOR_RGB2BGR) for f in out], 'out/ego_refined.mp4', fps=12.0, is_bgr=True)
print(f"DONE in {time.time()-t0:.0f}s -> out/ego_refined.mp4", flush=True)
