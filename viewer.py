#!/usr/bin/env python3
"""
viewer.py — interactive 3D scene from exo footage, with a PLACEABLE camera.

Opens a viser web viewer (http://127.0.0.1:8080) showing the scene reconstructed from
the exo video (point cloud + the exo camera frustums). You get a draggable 6DoF camera
gizmo you can move/aim ANYWHERE; "Render from camera" rasterizes the scene from that
pose and shows the synthesized view. Collect keyframes -> render a fly-through video.

Locally the render is the CPU splatter (no CUDA); on a CUDA box it's gsplat — same
placement UI either way.

Usage:
  python viewer.py                         # loads out/reconstruction.npz
  python viewer.py --geometry out/provided_geometry.npz
  # first generate a scene, e.g.:
  python run.py --mode upload --input data/synth_exo.mp4 --no-spawn
"""
import os
import argparse
import numpy as np

from src.geometry import w2c_from_c2w, camera_center_from_w2c


# ---- quaternion helpers (viser uses wxyz) ----
def wxyz_to_R(wxyz):
    w, x, y, z = wxyz
    n = (w*w + x*x + y*y + z*z) ** 0.5 or 1.0
    w, x, y, z = w/n, x/n, y/n, z/n
    return np.array([
        [1-2*(y*y+z*z),   2*(x*y-z*w),   2*(x*z+y*w)],
        [2*(x*y+z*w),   1-2*(x*x+z*z),   2*(y*z-x*w)],
        [2*(x*z-y*w),     2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def R_to_wxyz(R):
    t = np.trace(R)
    if t > 0:
        s = 0.5 / np.sqrt(t + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    else:
        i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
        if i == 0:
            s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            w = (R[2, 1] - R[1, 2]) / s; x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s; z = (R[0, 2] + R[2, 0]) / s
        elif i == 1:
            s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            w = (R[0, 2] - R[2, 0]) / s; x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s; z = (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            w = (R[1, 0] - R[0, 1]) / s; x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s; z = 0.25 * s
    return np.array([w, x, y, z])


def K_from_fov(H, W, fov_deg):
    f = (W / 2.0) / np.tan(np.radians(fov_deg) / 2.0)
    return np.array([[f, 0, W / 2.0], [0, f, H / 2.0], [0, 0, 1.0]], np.float32)


def gizmo_to_w2c(position, wxyz):
    c2w = np.eye(4)
    c2w[:3, :3] = wxyz_to_R(wxyz)
    c2w[:3, 3] = np.asarray(position)
    return w2c_from_c2w(c2w)


def slerp(q0, q1, t):
    q0 = q0 / np.linalg.norm(q0); q1 = q1 / np.linalg.norm(q1)
    d = np.dot(q0, q1)
    if d < 0:
        q1 = -q1; d = -d
    if d > 0.9995:
        return (q0 + t * (q1 - q0)) / np.linalg.norm(q0 + t * (q1 - q0))
    th = np.arccos(d); s = np.sin(th)
    return (np.sin((1 - t) * th) / s) * q0 + (np.sin(t * th) / s) * q1


def main():
    import viser
    from src.reconstruct import load_reconstruction, ReconResult
    from src.render_ego import render_ego

    ap = argparse.ArgumentParser()
    ap.add_argument('--geometry', default=None,
                    help='npz to load (default: out/reconstruction.npz, else provided_geometry.npz)')
    ap.add_argument('--out-dir', default='out')
    ap.add_argument('--host', default=os.environ.get('EXO2EGO_HOST', '127.0.0.1'),
                    help='bind address (use 0.0.0.0 on a RunPod box so the proxy can reach it)')
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--render-h', type=int, default=288)
    ap.add_argument('--render-w', type=int, default=384)
    ap.add_argument('--backend', default='auto', choices=['auto', 'cpu', 'gsplat'])
    args = ap.parse_args()

    # load the reconstructed scene
    geo = args.geometry
    if geo is None:
        cand = [os.path.join(args.out_dir, 'reconstruction.npz'),
                os.path.join(args.out_dir, 'provided_geometry.npz')]
        geo = next((c for c in cand if os.path.isfile(c)), None)
    if geo is None or not os.path.isfile(geo):
        raise SystemExit("No scene found. Generate one first, e.g.:\n"
                         "  python run.py --mode upload --input data/synth_exo.mp4 --no-spawn")
    d = np.load(geo, allow_pickle=True)
    recon = ReconResult(d['points'], d['colors'], d['cam_extrinsics'],
                        d['cam_intrinsics'], tuple(int(x) for x in d['image_hw']),
                        str(d['method']) if 'method' in d else 'loaded')
    print(f"Loaded {len(recon.points):,} points from {geo}")

    server = viser.ViserServer(host=args.host, port=args.port)
    server.scene.set_up_direction('-y')   # our world up is -y (OpenCV)

    # scene: point cloud
    ext = recon.points.max(0) - recon.points.min(0)
    psize = float(np.max(ext)) * 0.004 + 1e-4
    server.scene.add_point_cloud('/scene/cloud', points=recon.points.astype(np.float32),
                                 colors=recon.colors.astype(np.uint8), point_size=psize,
                                 point_shape='circle')
    # exo camera frustums (static, where the footage came from)
    for i, w2c in enumerate(recon.cam_extrinsics):
        c = camera_center_from_w2c(w2c)
        R = w2c[:3, :3].T
        server.scene.add_camera_frustum(f'/scene/exo_{i}', fov=1.0, aspect=1.0, scale=0.15,
                                        color=(80, 160, 255),
                                        position=c.astype(np.float32),
                                        wxyz=R_to_wxyz(R).astype(np.float32))

    # placeable capture camera — start at a sensible spot (in front of the action)
    center = recon.points.mean(0)
    start = center.copy(); start[2] -= float(np.max(ext)) * 0.5
    gizmo = server.scene.add_transform_controls('/capture', scale=0.4)
    gizmo.position = start.astype(np.float32)
    gizmo.wxyz = np.array([1, 0, 0, 0], np.float32)

    # GUI
    server.gui.add_markdown("### Placeable camera\nDrag the gizmo, then **Render from camera**.")
    fov = server.gui.add_slider('FOV', min=30, max=120, step=1, initial_value=70)
    render_btn = server.gui.add_button('Render from camera')
    auto = server.gui.add_checkbox('Auto-render on move', initial_value=False)
    kf_btn = server.gui.add_button('Add keyframe')
    path_btn = server.gui.add_button('Render path -> video')
    info = server.gui.add_markdown('')
    view_handles = {'img': None}
    keyframes = []

    H, W = args.render_h, args.render_w

    def render_current():
        K = K_from_fov(H, W, fov.value)
        w2c = gizmo_to_w2c(gizmo.position, gizmo.wxyz)
        r = render_ego(recon.points, recon.colors, w2c[None].astype(np.float32),
                       K[None], (H, W), output_dir=args.out_dir,
                       backend=args.backend, save=False)
        rgb = r.rgb[0]
        holes = float((r.masks[0] > 0).mean()) * 100
        # show on the gizmo's frustum + as a GUI image
        server.scene.add_camera_frustum('/capture/view', fov=np.radians(fov.value),
                                        aspect=W / H, scale=0.5, image=rgb,
                                        position=np.asarray(gizmo.position, np.float32),
                                        wxyz=np.asarray(gizmo.wxyz, np.float32))
        if view_handles['img'] is not None:
            view_handles['img'].remove()
        view_handles['img'] = server.gui.add_image(rgb, label='Rendered view')
        info.content = f"holes: {holes:.0f}%  |  pos {np.round(gizmo.position,2)}"

    @render_btn.on_click
    def _(_):
        render_current()

    @gizmo.on_update
    def _(_):
        if auto.value:
            render_current()

    @kf_btn.on_click
    def _(_):
        keyframes.append((np.array(gizmo.position), np.array(gizmo.wxyz), fov.value))
        info.content = f"{len(keyframes)} keyframe(s) saved"

    @path_btn.on_click
    def _(_):
        if len(keyframes) < 2:
            info.content = "Add at least 2 keyframes first."
            return
        from src.utils import write_video
        frames_per_seg = 15
        extr, Ks = [], []
        for a, b in zip(keyframes[:-1], keyframes[1:]):
            for s in np.linspace(0, 1, frames_per_seg, endpoint=False):
                pos = (1 - s) * a[0] + s * b[0]
                q = slerp(a[1], b[1], s)
                fv = (1 - s) * a[2] + s * b[2]
                extr.append(gizmo_to_w2c(pos, q)); Ks.append(K_from_fov(H, W, fv))
        r = render_ego(recon.points, recon.colors, np.stack(extr).astype(np.float32),
                       np.stack(Ks).astype(np.float32), (H, W),
                       output_dir=args.out_dir, backend=args.backend, save=False)
        path = os.path.join(args.out_dir, 'freecam.mp4')
        write_video(list(r.rgb), path, fps=15)
        info.content = f"wrote {path} ({len(extr)} frames)"

    render_current()
    print(f"viser viewer at http://127.0.0.1:{args.port}  (Ctrl-C to stop)")
    server.sleep_forever()


if __name__ == '__main__':
    main()
