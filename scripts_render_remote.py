#!/usr/bin/env python3
"""Render the dense provided-geometry cloud at the GT ego poses via the RunPod gsplat
/render endpoint, in POSE CHUNKS (proxy ~100s cap; response is ~2.4MB/frame). Overwrites
out/ego/rgb_*.png + mask_*.png so the fill + benchmark stages consume the gsplat render."""
import os, sys, glob, time
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.remote import remote_render, remote_available
from src.render_ego import save_ego_render, EgoRender

assert remote_available('gsplat', timeout=40), "remote /render (gsplat) not available"

g = np.load('out/provided_geometry.npz')
pts, col = g['points'].astype(np.float32), g['colors'].astype(np.uint8)
pose = np.load('out/ego_pose.npz')
ext, K = pose['extrinsics'].astype(np.float32), pose['intrinsics'][0].astype(np.float32)
H, W = int(pose['image_hw'][0]), int(pose['image_hw'][1])
T = len(ext)
print(f"gsplat rendering {len(pts):,} pts at {T} GT ego poses @ {W}x{H}", flush=True)

CH = 8
rgb = np.zeros((T, H, W, 3), np.uint8)
depth = np.zeros((T, H, W), np.float32)
alpha = np.zeros((T, H, W), np.float32)
masks = np.zeros((T, H, W), np.uint8)
t0 = time.time()
for s in range(0, T, CH):
    e = min(s + CH, T)
    ct = time.time()
    r = remote_render(pts, col, ext[s:e], K, (H, W), timeout=110)
    rgb[s:e], depth[s:e], alpha[s:e], masks[s:e] = r.rgb, r.depth, r.alpha, r.masks
    print(f"  poses {s:2d}-{e-1:2d}  {time.time()-ct:5.1f}s  holes "
          f"{float((r.masks>0).mean())*100:4.1f}%  [{e}/{T}]", flush=True)

render = EgoRender(rgb, depth, alpha, masks, 'remote-gsplat')
save_ego_render(render, 'out')   # writes out/ego/rgb_*.png, mask_*.png, out/ego_raw.mp4
print(f"DONE render in {time.time()-t0:.0f}s; mean holes "
      f"{float((masks>0).mean())*100:.1f}% -> out/ego/", flush=True)
