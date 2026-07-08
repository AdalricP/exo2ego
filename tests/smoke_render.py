"""
Pure-numpy smoke test for the CPU z-buffer rendering logic (no cv2/torch).
Mirrors src/render_ego._render_cpu's combined-offset z-buffer so we lock in the
"nearest point wins across the whole splat footprint" fix.

Run:  python3 tests/smoke_render.py
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
from src.geometry import project_points, look_at_c2w, w2c_from_c2w

PASS, FAIL = 0, 0
def check(name, cond):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  PASS  {name}")
    else: FAIL += 1; print(f"  FAIL  {name}")


def zbuffer_render(points, colors, w2c, K, H, W, splat_radius=0):
    """Standalone copy of render_ego._render_cpu's core (single combined pass)."""
    uv, depth, valid = project_points(points, w2c, K)
    u = np.round(uv[:, 0]).astype(np.int64)
    v = np.round(uv[:, 1]).astype(np.int64)
    rng = range(-splat_radius, splat_radius + 1)
    offsets = [(dx, dy) for dx in rng for dy in rng]
    flats, ds, cs = [], [], []
    for dx, dy in offsets:
        uu, vv = u + dx, v + dy
        m = valid & (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
        if not m.any():
            continue
        flats.append(vv[m] * W + uu[m]); ds.append(depth[m]); cs.append(colors[m])
    zbuf = np.full(H * W, np.inf)
    cbuf = np.zeros((H * W, 3), np.uint8)
    if flats:
        flat = np.concatenate(flats); d = np.concatenate(ds); c = np.concatenate(cs)
        order = np.argsort(-d)
        cbuf[flat[order]] = c[order]
        np.minimum.at(zbuf, flat, d)
    hit = np.isfinite(zbuf)
    return cbuf.reshape(H, W, 3), np.where(hit, zbuf, 0).reshape(H, W), hit.reshape(H, W)


print("== render (z-buffer) smoke test ==")
H, W = 64, 64
K = np.array([[80., 0, W/2], [0, 80., H/2], [0, 0, 1.]])

# Build a frontal colored plane (a 20x20 grid) at world z=3, centered on origin.
g = np.linspace(-1, 1, 20)
gx, gy = np.meshgrid(g, g)
plane = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 3.0)], axis=1)
colors = np.tile(np.array([[200, 50, 50]], np.uint8), (len(plane), 1))

# Camera at origin looking at +z (straight at the plane center).
c2w = look_at_c2w(np.array([0., 0., 0.]), np.array([0., 0., 3.]))
w2c = w2c_from_c2w(c2w)

rgb, depth, hit = zbuffer_render(plane, colors, w2c, K, H, W, splat_radius=1)
check("plane renders some coverage", hit.sum() > 50)
check("covered pixels carry the plane color", (rgb[hit] == [200, 50, 50]).all())
check("covered depth ~3.0", np.allclose(depth[hit], 3.0, atol=0.2))
check("center pixel is covered", hit[H//2, W//2])

# Occlusion: add a nearer GREEN point dead center (z=1.5). It must win the center pixel.
near = np.array([[0., 0., 1.5]])
near_c = np.array([[0, 220, 0]], np.uint8)
pts2 = np.concatenate([plane, near])
col2 = np.concatenate([colors, near_c])
rgb2, depth2, hit2 = zbuffer_render(pts2, col2, w2c, K, H, W, splat_radius=0)
cx, cy = W//2, H//2
check("nearer point wins center pixel (color)", tuple(rgb2[cy, cx]) == (0, 220, 0))
check("nearer point wins center pixel (depth ~1.5)", abs(depth2[cy, cx] - 1.5) < 0.2)

# Camera looking AWAY from the plane sees nothing.
c2w_away = look_at_c2w(np.array([0., 0., 0.]), np.array([0., 0., -3.]))
w2c_away = w2c_from_c2w(c2w_away)
_, _, hit_away = zbuffer_render(plane, colors, w2c_away, K, H, W, splat_radius=1)
check("camera facing away sees nothing", hit_away.sum() == 0)

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
