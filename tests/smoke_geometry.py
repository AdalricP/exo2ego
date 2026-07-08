"""
Pure-numpy smoke test for the geometry conventions (no cv2/torch needed).
Validates the w2c/c2w roundtrip, projection, unprojection, and that a camera
sees what's in front of it and not what's behind — the conventions most likely
to be silently wrong.

Run:  python3 tests/smoke_geometry.py
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
from src.geometry import (look_at_c2w, w2c_from_c2w, camera_center_from_w2c,
                          project_points, unproject_depth, median_nn_distance)

PASS, FAIL = 0, 0
def check(name, cond):
    global PASS, FAIL
    if cond:
        PASS += 1; print(f"  PASS  {name}")
    else:
        FAIL += 1; print(f"  FAIL  {name}")

print("== geometry smoke test ==")

# 1. c2w/w2c roundtrip recovers the camera center
eye = np.array([1.0, 2.0, -3.0])
target = np.array([0.0, 0.0, 0.0])
c2w = look_at_c2w(eye, target)
w2c = w2c_from_c2w(c2w)
C = camera_center_from_w2c(w2c)
check("camera center recovered from w2c", np.allclose(C, eye, atol=1e-6))
check("w2c @ c2w == I", np.allclose(w2c @ c2w, np.eye(4), atol=1e-6))

# 2. target projects near the principal point (camera looks AT target)
K = np.array([[500., 0, 320.], [0, 500., 240.], [0, 0, 1.]])
uv, depth, valid = project_points(target[None], w2c, K)
check("target is in front of camera (depth>0)", valid[0] and depth[0] > 0)
check("target projects to principal point (cx,cy)",
      np.allclose(uv[0], [320., 240.], atol=1e-3))

# 3. a point behind the camera is marked invalid
behind = eye + (eye - target)  # further from target, behind the camera
uv_b, depth_b, valid_b = project_points(behind[None], w2c, K)
check("point behind camera flagged invalid", (not valid_b[0]) or depth_b[0] <= 0)

# 4. unproject -> project roundtrip
H, W = 48, 64
Ksmall = np.array([[60., 0, W/2], [0, 60., H/2], [0, 0, 1.]])
depth_map = np.full((H, W), 2.0)
pts_cam = unproject_depth(depth_map, Ksmall, c2w=None)  # camera-space points
uv2, d2, v2 = project_points(pts_cam, np.eye(4), Ksmall)
us, vs = np.meshgrid(np.arange(W), np.arange(H))
expected = np.stack([us.ravel(), vs.ravel()], axis=1).astype(float)
check("unproject->project roundtrip (pixels)", np.allclose(uv2, expected, atol=1e-4))
check("roundtrip depth preserved", np.allclose(d2, 2.0, atol=1e-4))

# 5. depth ordering: nearer point has smaller Zc
near = target + (eye - target) * 0.2   # closer to camera than target
far = target
uvn, dn, _ = project_points(np.stack([near, far]), w2c, K)
check("nearer point has smaller depth", dn[0] < dn[1])

# 6. median NN distance is positive and sane on a grid
grid = np.stack(np.meshgrid(np.arange(5), np.arange(5), np.arange(5)), -1).reshape(-1, 3).astype(float)
nn = median_nn_distance(grid)
check("median NN distance ~1 on unit grid", 0.5 < nn < 1.6)

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
