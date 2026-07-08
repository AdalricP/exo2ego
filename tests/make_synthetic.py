"""
Generate a synthetic third-person clip so the whole pipeline can be exercised end-to-end
without real data. Renders a simple textured 3D scene (ground plane + a few colored
boxes) from a slowly panning camera -> real parallax, so reconstruction/depth and the
ego render have actual structure to work with.

Run (inside the venv):  python tests/make_synthetic.py --out data/synth_exo.mp4
"""
import os, sys, argparse
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import cv2
from src.geometry import look_at_c2w, w2c_from_c2w, project_points


def build_scene():
    """A ground grid + a few axis-aligned colored boxes, as dense colored points."""
    pts, cols = [], []
    rng = np.random.default_rng(0)

    # ground plane (z is depth/forward, y is down): spread in x (right) and z (forward)
    gx = np.linspace(-3, 3, 120)
    gz = np.linspace(1.5, 7, 120)
    GX, GZ = np.meshgrid(gx, gz)
    ground = np.stack([GX.ravel(), np.full(GX.size, 1.0), GZ.ravel()], axis=1)
    # checker color
    chk = (((GX*2).astype(int) + (GZ*2).astype(int)) % 2).ravel()
    gcol = np.where(chk[:, None] == 0, np.array([90, 90, 110]), np.array([150, 150, 170]))
    pts.append(ground); cols.append(gcol)

    # a few colored boxes sitting on the ground
    boxes = [((-1.2, 0.2, 3.0), (0.5, 0.8, 0.5), (60, 80, 220)),
             ((0.9, 0.4, 4.2), (0.6, 0.6, 0.6), (70, 200, 90)),
             ((0.0, 0.5, 5.5), (0.7, 0.5, 0.7), (220, 170, 50))]
    for (cx, cy, cz), (sx, sy, sz), color in boxes:
        n = 4000
        p = rng.uniform(-0.5, 0.5, (n, 3)) * np.array([sx, sy, sz]) + np.array([cx, 1.0 - cy, cz])
        pts.append(p)
        cols.append(np.tile(np.array(color), (n, 1)) + rng.integers(-15, 15, (n, 3)))

    P = np.concatenate(pts).astype(np.float64)
    C = np.clip(np.concatenate(cols), 0, 255).astype(np.uint8)
    return P, C


def render_view(P, C, w2c, K, H, W):
    uv, depth, valid = project_points(P, w2c, K)
    u = np.round(uv[:, 0]).astype(np.int64)
    v = np.round(uv[:, 1]).astype(np.int64)
    img = np.full((H, W, 3), 30, np.uint8)
    zbuf = np.full((H, W), np.inf)
    m = valid & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    # painter's: far -> near so nearest wins
    order = np.argsort(-depth[m])
    uu, vv, dd, cc = u[m][order], v[m][order], depth[m][order], C[m][order]
    # splat 2x2 for density
    for ox in (0, 1):
        for oy in (0, 1):
            xx = np.clip(uu + ox, 0, W-1); yy = np.clip(vv + oy, 0, H-1)
            img[yy, xx] = cc[:, ::-1]  # RGB->BGR for cv2
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data/synth_exo.mp4')
    ap.add_argument('--frames', type=int, default=60)
    ap.add_argument('--w', type=int, default=640)
    ap.add_argument('--h', type=int, default=480)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)

    P, C = build_scene()
    H, W = args.h, args.w
    f = 0.9 * W
    K = np.array([[f, 0, W/2], [0, f, H/2], [0, 0, 1.]])

    target = np.array([0.0, 0.7, 4.0])
    from src.utils import write_video

    # --- EXO: camera pans left->right (third-person, parallax) ---
    exo_frames = []
    for i in range(args.frames):
        t = i / max(args.frames - 1, 1)
        eye = np.array([-1.5 + 3.0*t, 0.2, -0.5])
        w2c = w2c_from_c2w(look_at_c2w(eye, target))
        exo_frames.append(render_view(P, C, w2c, K, H, W))  # BGR
    write_video(exo_frames, args.out, fps=15, is_bgr=True)
    print(f"wrote {args.out}  (EXO, {args.frames} frames, {W}x{H})")

    # --- EGO: a first-person camera moving IN toward the table (known pose) ---
    # We render the TRUE ego video AND save its per-frame pose, so the pipeline can
    # reconstruct from the exo video and render from this SAME viewpoint -> a fair
    # ego-predicted vs ego-true comparison.
    ego_out = os.path.splitext(args.out)[0].replace('_exo', '') + '_ego.mp4'
    pose_out = os.path.splitext(ego_out)[0] + '_pose.npz'
    ego_frames, extr = [], []
    for i in range(args.frames):
        t = i / max(args.frames - 1, 1)
        eye = np.array([-0.3 + 0.6*t, -0.1 + 0.3*t, 1.2 + 1.4*t])  # move in & down-ish
        w2c = w2c_from_c2w(look_at_c2w(eye, target))
        ego_frames.append(render_view(P, C, w2c, K, H, W))  # BGR
        extr.append(w2c)
    write_video(ego_frames, ego_out, fps=15, is_bgr=True)
    np.savez(pose_out, extrinsics=np.stack(extr).astype(np.float32),
             intrinsics=np.tile(K.astype(np.float32), (args.frames, 1, 1)),
             image_hw=np.array([H, W], np.int32))
    print(f"wrote {ego_out}  (EGO ground-truth, {args.frames} frames)")
    print(f"wrote {pose_out}  (ego camera poses)")


if __name__ == '__main__':
    main()
