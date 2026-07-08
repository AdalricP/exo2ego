"""
Ego-Exo4D take -> exo2ego geometry (provided cloud + cameras + GT ego pose).

Reads a downloaded Ego-Exo4D take (via data.py / the egoexo CLI) and produces the two
npz files the pipeline consumes, ALL IN THE EGO-EXO4D WORLD FRAME so the scene and the
ground-truth ego pose align by construction (no registration needed):

  out/provided_geometry.npz : semidense point cloud (COLORIZED from the exo views) +
                              exo camera w2c + pinhole-approx K   (-> --use-provided-geometry)
  out/ego_pose.npz          : per-frame ego camera w2c + pinhole K + image_hw
                              (-> --use-gt-ego --gt-ego-pose out/ego_pose.npz)

Formats (verified against a real take, cmu_bike01_2, on 2026-06-28):
  trajectory/closed_loop_trajectory.csv  : tracking_timestamp_us, t_world_device(xyz),
                                           q_world_device(xyzw)  @1000Hz, trimmed to take.
  trajectory/online_calibration.jsonl    : per-frame CameraCalibrations; 'camera-rgb' gives
                                           Projection.Params=[f,cx,cy,...] (FisheyeRadTanThinPrism)
                                           + T_Device_Camera{Translation, UnitQuaternion=[w,[x,y,z]]}.
  trajectory/gopro_calibs.csv            : exo cam T_world_cam(xyzw) + KANNALABRANDTK3 intrinsics.
  trajectory/semidense_points.csv.gz     : px/py/pz_world (+ dist_std) — colorless.

CAVEAT (documented in docs/BENCHMARKING.md): the Aria RGB is a strong fisheye; we render
with a PINHOLE approx at its central focal, so edge pixels won't pixel-align. The benchmark
masks to the fisheye's valid region; full rectification is the next refinement.
"""
import os
import csv
import gzip
import json
import shutil
from typing import Optional, Tuple, List
import numpy as np
import cv2

from src.utils import status_banner, print_status, logger, write_video
from src.geometry import project_points, look_at_c2w, w2c_from_c2w


# ----------------------------------------------------------------------------- math
def quat_to_R(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Unit quaternion (scalar-last) -> 3x3 rotation."""
    n = np.sqrt(qx*qx + qy*qy + qz*qz + qw*qw)
    if n < 1e-12:
        return np.eye(3)
    qx, qy, qz, qw = qx/n, qy/n, qz/n, qw/n
    return np.array([
        [1-2*(qy*qy+qz*qz), 2*(qx*qy-qz*qw),   2*(qx*qz+qy*qw)],
        [2*(qx*qy+qz*qw),   1-2*(qx*qx+qz*qz), 2*(qy*qz-qx*qw)],
        [2*(qx*qz-qy*qw),   2*(qy*qz+qx*qw),   1-2*(qx*qx+qy*qy)],
    ])


def se3(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t).reshape(3)
    return T


def inv_se3(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


# ----------------------------------------------------------------------------- loaders
def load_closed_loop(csv_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """-> (ts_us [N], T_world_device [N,4,4] camera-to-world for the DEVICE frame)."""
    ts, mats = [], []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            ts.append(int(row['tracking_timestamp_us']))
            t = [float(row['tx_world_device']), float(row['ty_world_device']),
                 float(row['tz_world_device'])]
            R = quat_to_R(float(row['qx_world_device']), float(row['qy_world_device']),
                          float(row['qz_world_device']), float(row['qw_world_device']))
            mats.append(se3(R, t))
    return np.array(ts, dtype=np.int64), np.stack(mats)


def load_rgb_calib(jsonl_path: str) -> dict:
    """First-frame Aria 'camera-rgb' calib: T_device_camera (4x4), focal, native size, and
    the full 15 FisheyeRadTanThinPrism params (for rectification in src/fisheye.py)."""
    with open(jsonl_path) as f:
        d = json.loads(f.readline())
    cam = next(c for c in d['CameraCalibrations'] if c.get('Label') == 'camera-rgb')
    p = cam['Projection']['Params']
    f_px, cx, cy = float(p[0]), float(p[1]), float(p[2])
    tr = cam['T_Device_Camera']['Translation']
    qw, (qx, qy, qz) = cam['T_Device_Camera']['UnitQuaternion']  # scalar-first [w,[x,y,z]]
    T_dev_cam = se3(quat_to_R(qx, qy, qz, qw), tr)
    native = int(round(2 * cx))   # Aria RGB is square; principal point ~ center
    return {'T_device_camera': T_dev_cam, 'f': f_px, 'cx': cx, 'cy': cy, 'native': native,
            'params': np.asarray(p, dtype=np.float64)}


def load_gopro_calibs(csv_path: str) -> dict:
    """-> {cam_uid: {T_world_cam(4x4 c2w), fx,fy,cx,cy(KB), dist[4], w,h}}."""
    out = {}
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            R = quat_to_R(float(row['qx_world_cam']), float(row['qy_world_cam']),
                          float(row['qz_world_cam']), float(row['qw_world_cam']))
            t = [float(row['tx_world_cam']), float(row['ty_world_cam']),
                 float(row['tz_world_cam'])]
            out[row['cam_uid']] = {
                'T_world_cam': se3(R, t),
                'fx': float(row['intrinsics_0']), 'fy': float(row['intrinsics_1']),
                'cx': float(row['intrinsics_2']), 'cy': float(row['intrinsics_3']),
                'dist': np.array([float(row[f'intrinsics_{i}']) for i in (4, 5, 6, 7)]),
                'w': int(float(row['image_width'])), 'h': int(float(row['image_height'])),
            }
    return out


def load_semidense(gz_path: str, max_pts: int = 400_000,
                   dist_std_max: float = 0.05) -> np.ndarray:
    """World-frame semidense points, filtered by tracking std, subsampled to max_pts."""
    pts = []
    with gzip.open(gz_path, 'rt') as f:
        for row in csv.DictReader(f):
            if float(row.get('dist_std', 0.0)) > dist_std_max:
                continue
            pts.append((float(row['px_world']), float(row['py_world']),
                        float(row['pz_world'])))
    P = np.array(pts, dtype=np.float64)
    if len(P) > max_pts:
        idx = np.random.default_rng(0).choice(len(P), max_pts, replace=False)
        P = P[idx]
    return P


# ----------------------------------------------------------------------------- colorize
def colorize_points(points: np.ndarray, take_dir: str, gopro: dict,
                    exo_cams: List[str], frame_frac: float = 0.5) -> np.ndarray:
    """Sample point colors from exo views using the exact KB fisheye projection.

    For each exo cam we transform points into its frame, project with cv2.fisheye, and
    sample RGB from one mid-clip frame. First cam to see a point (nearest, z>0) wins.
    Points seen by no exo stay gray. Returns uint8 [N,3] RGB.
    """
    N = len(points)
    colors = np.full((N, 3), 128, np.uint8)
    best_z = np.full(N, np.inf)
    vid_dir = os.path.join(take_dir, 'frame_aligned_videos', 'downscaled', '448')
    for cam in exo_cams:
        if cam not in gopro:
            continue
        vpath = os.path.join(vid_dir, f'{cam}.mp4')
        if not os.path.isfile(vpath):
            continue
        cap = cv2.VideoCapture(vpath)
        nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(nfr * frame_frac))
        ok, frame = cap.read()
        cap.release()
        if not ok:
            continue
        g = gopro[cam]
        s = H / g['h']                      # downscale factor (native 2160 -> 448)
        K = np.array([[g['fx']*s, 0, g['cx']*s], [0, g['fy']*s, g['cy']*s], [0, 0, 1]])
        w2c = inv_se3(g['T_world_cam'])
        cam_pts = (w2c[:3, :3] @ points.T + w2c[:3, 3:4]).T   # [N,3]
        z = cam_pts[:, 2]
        front = z > 1e-3
        if front.sum() == 0:
            continue
        proj, _ = cv2.fisheye.projectPoints(
            cam_pts[front][None].astype(np.float64), np.zeros(3), np.zeros(3),
            K, g['dist'].reshape(1, 4))
        uv = proj.reshape(-1, 2)
        u = np.round(uv[:, 0]).astype(int)
        v = np.round(uv[:, 1]).astype(int)
        inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        gi = np.where(front)[0][inb]        # global indices that landed in-frame
        zin = z[front][inb]
        closer = zin < best_z[gi]
        gi, u, v = gi[closer], u[inb][closer], v[inb][closer]
        best_z[gi] = zin[closer]
        colors[gi] = frame[v, u][:, ::-1]   # BGR -> RGB
    seen = int(np.isfinite(best_z).sum())
    print_status(f'colorized', f'{seen}/{N} pts from exo {exo_cams}')
    return colors


# ----------------------------------------------------------------------------- builders
def build_ego_pose_npz(take_dir: str, out_npz: str, num_frames: int = 60,
                       fps: float = 30.0, fov_deg: float = 90.0) -> Tuple[int, int]:
    """Ego pinhole poses (w2c) at num_frames evenly across the take. Returns ego (H,W).

    Intrinsics are a LINEAR pinhole K at `fov_deg` (the rectification target); the full
    fisheye params are stored in the npz so benchmark.py can rectify the GT fisheye video
    to this same K before scoring. See src/fisheye.py."""
    from src.fisheye import FisheyeCalib, linear_K
    traj = os.path.join(take_dir, 'trajectory')
    ts, Twd = load_closed_loop(os.path.join(traj, 'closed_loop_trajectory.csv'))
    rgb = load_rgb_calib(os.path.join(traj, 'online_calibration.jsonl'))
    ego_video = os.path.join(take_dir, 'frame_aligned_videos', 'downscaled', '448',
                             'aria01_214-1.mp4')
    cap = cv2.VideoCapture(ego_video)
    nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    cal = FisheyeCalib.from_params(rgb['params'], rgb['native'], rgb['native']).scaled(W, H)
    K = linear_K(cal, fov_deg=fov_deg, out_hw=(H, W)).astype(np.float32)

    # World up is +Z (gravity_world = [0,0,-9.81] in the trajectory). The Aria RGB is
    # mounted ~90° rotated, so the calibrated camera ROLL is unreliable for our pinhole
    # renderer (a pure roll fix leaves the view incoherent — verified empirically). We
    # therefore rebuild each ego pose as a LEVEL camera at the true eye position looking
    # along the true gaze forward, with roll fixed by gravity. This preserves eye
    # position (3 DoF) + gaze yaw/pitch (2 DoF) and drops only the (small) head roll.
    WORLD_UP = np.array([0.0, 0.0, 1.0])
    sel = np.linspace(0, nfr - 1, num_frames).astype(int)
    extr = []
    for fi in sel:
        t_us = ts[0] + (fi / fps) * 1e6
        ti = int(np.clip(np.searchsorted(ts, t_us), 0, len(ts) - 1))
        c2w = Twd[ti] @ rgb['T_device_camera']      # device->world @ cam->device
        eye = c2w[:3, 3]
        fwd = c2w[:3, 2]                            # camera optical axis in world
        level = look_at_c2w(eye, eye + fwd, up=WORLD_UP)
        extr.append(w2c_from_c2w(level))
    extr = np.stack(extr).astype(np.float32)
    intr = np.tile(K, (num_frames, 1, 1)).astype(np.float32)
    os.makedirs(os.path.dirname(out_npz) or '.', exist_ok=True)
    np.savez(out_npz, extrinsics=extr, intrinsics=intr,
             image_hw=np.array([H, W], np.int32),
             fisheye_params=rgb['params'].astype(np.float64),
             fisheye_native=np.array([rgb['native'], rgb['native']], np.int32))
    print_status('ego_pose.npz', f'{num_frames} poses, {W}x{H}, linear f={K[0,0]:.1f}px '
                 f'(fov {fov_deg:.0f}°), +fisheye calib -> {out_npz}')
    return H, W


def build_provided_geometry_npz(take_dir: str, out_npz: str, exo_cam: str = 'cam04',
                                color_cams: Optional[List[str]] = None,
                                max_pts: int = 400_000) -> None:
    """Colorized semidense cloud + exo camera (w2c, pinhole-approx K) -> provided_geometry."""
    traj = os.path.join(take_dir, 'trajectory')
    gopro = load_gopro_calibs(os.path.join(traj, 'gopro_calibs.csv'))
    P = load_semidense(os.path.join(traj, 'semidense_points.csv.gz'), max_pts=max_pts)
    color_cams = color_cams or [c for c in ('cam04', 'cam01', 'cam02', 'cam03') if c in gopro]
    C = colorize_points(P, take_dir, gopro, color_cams)

    # exo camera (for dashboard frustum / heuristic anchor; not used when --use-gt-ego)
    exo_dir = os.path.join(take_dir, 'frame_aligned_videos', 'downscaled', '448')
    cap = cv2.VideoCapture(os.path.join(exo_dir, f'{exo_cam}.mp4'))
    Wd = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 796
    Hd = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 448
    cap.release()
    g = gopro[exo_cam]
    s = Hd / g['h']
    K = np.array([[g['fx']*s, 0, g['cx']*s], [0, g['fy']*s, g['cy']*s], [0, 0, 1]], np.float32)
    w2c = inv_se3(g['T_world_cam']).astype(np.float32)

    os.makedirs(os.path.dirname(out_npz) or '.', exist_ok=True)
    np.savez(out_npz, points=P.astype(np.float32), colors=C.astype(np.uint8),
             cam_extrinsics=w2c[None], cam_intrinsics=K[None],
             image_hw=np.array([Hd, Wd], np.int32))
    print_status('provided_geometry.npz', f'{len(P):,} pts, exo {exo_cam} -> {out_npz}')


def export_videos(take_dir: str, exo_cam: str, data_dir: str = 'data') -> Tuple[str, str]:
    """Copy the downscaled ego + exo mp4s to data/ego.mp4 / data/exo.mp4."""
    src = os.path.join(take_dir, 'frame_aligned_videos', 'downscaled', '448')
    os.makedirs(data_dir, exist_ok=True)
    ego_dst = os.path.join(data_dir, 'ego.mp4')
    exo_dst = os.path.join(data_dir, 'exo.mp4')
    shutil.copy(os.path.join(src, 'aria01_214-1.mp4'), ego_dst)
    shutil.copy(os.path.join(src, f'{exo_cam}.mp4'), exo_dst)
    return exo_dst, ego_dst


def prepare(take_dir: str, out_dir: str = 'out', data_dir: str = 'data',
            exo_cam: str = 'cam04', num_frames: int = 60, max_pts: int = 400_000) -> dict:
    """Full prep for one take. Writes data/exo.mp4, data/ego.mp4, out/provided_geometry.npz,
    out/ego_pose.npz. Returns the paths the benchmark needs."""
    status_banner('EGOEXO4D PREP', os.path.basename(take_dir.rstrip('/')))
    exo, ego = export_videos(take_dir, exo_cam, data_dir)
    build_provided_geometry_npz(take_dir, os.path.join(out_dir, 'provided_geometry.npz'),
                                exo_cam=exo_cam, max_pts=max_pts)
    build_ego_pose_npz(take_dir, os.path.join(out_dir, 'ego_pose.npz'),
                       num_frames=num_frames)
    return {'exo': exo, 'gt': ego, 'gt_ego_pose': os.path.join(out_dir, 'ego_pose.npz'),
            'provided_geometry': os.path.join(out_dir, 'provided_geometry.npz')}


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description="Ego-Exo4D take -> exo2ego geometry/pose npz")
    ap.add_argument('take_dir', help='e.g. data/egoexo/takes/cmu_bike01_2')
    ap.add_argument('--out-dir', default='out')
    ap.add_argument('--data-dir', default='data')
    ap.add_argument('--exo-cam', default='cam04')
    ap.add_argument('--frames', type=int, default=60)
    ap.add_argument('--max-pts', type=int, default=400_000)
    args = ap.parse_args()
    paths = prepare(args.take_dir, args.out_dir, args.data_dir, args.exo_cam,
                    args.frames, args.max_pts)
    print("\nNext:")
    print(f"  python benchmark.py --input {paths['exo']} --gt {paths['gt']} \\")
    print(f"      --gt-ego-pose {paths['gt_ego_pose']} --use-provided-geometry \\")
    print(f"      --method monocular --render-backend cpu")
