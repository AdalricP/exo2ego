#!/usr/bin/env python3
"""
data_egoexor.py — pull a real paired ego+exo take from the EgoExOR dataset
(github.com/ardamamur/egoexor, Apache-2.0, no license wall) and adapt it into the
exo2ego pipeline. Complements data.py (Ego-Exo4D), which needs a license.

What it produces (from ONE take, without downloading the whole multi-GB H5 — it
remote-slices only the frames/cameras it needs over HTTP range reads):
  data/exo.mp4               an exocentric (third-person) camera view -> pipeline input
  data/ego.mp4               an egocentric (wearable) view -> GROUND-TRUTH first-person
  out/provided_geometry.npz  world-frame point cloud + exo camera calib (intr/extr)
                             -> consumed by reconstruct.py --use-provided-geometry

Verified against the real dataset (2026-06-23):
  - take path: /data/{PROC}/{n}/take/{m}  (legacy) ; sources order in group attrs
      take/sources.attrs: source_count, source_0..N  (index -> source name)
  - frames/rgb            [F, num_cameras, 336, 336, 3] uint8
  - point_cloud/coords    [F, 2500, 3] float32 (WORLD frame); colors [F,2500,3] 0..1
  - EGO sources (wearable): head_surgeon, assistant, circulator, anesthetist
  - EXO sources: microscope, external_1..5, or_light, simstation, ultrasound
  - exo calibration: repo data/calibration/exocentric/camera0{1..5}.json
      value0/camera_pose/translation{m00,m10,m20} + rotation{x,y,z,w}  (c2w, world)
      value0/color_parameters/{fov_x(fx),fov_y(fy),c_x,c_y,width,height}
  NOTE some takes (e.g. ultrasound_1) ship an all-zero point cloud; MISS takes are
  populated. We skip all-zero frames and warn if none are valid.
"""
import os
import json
import argparse
import urllib.request

import numpy as np
import cv2

from src.utils import status_banner, print_status, ensure_dir, logger, write_video
from src.geometry import w2c_from_c2w

EGO_SOURCES = {"head_surgeon", "assistant", "circulator", "anesthetist"}
CALIB_BASE = ("https://raw.githubusercontent.com/ardamamur/egoexor/main/"
              "data/calibration/exocentric/")
# external_k -> camera0k.json
EXTERNAL_TO_CALIB = {f"external_{k}": f"camera0{k}.json" for k in range(1, 6)}


# -----------------------------------------------------------------------------
# H5 access (remote by default; local path if you've downloaded the take)
# -----------------------------------------------------------------------------
def _open_h5(repo, h5_file, local_h5):
    import h5py
    if local_h5:
        print_status('H5 source', f'local {local_h5}')
        return h5py.File(local_h5, 'r'), None
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    path = f'datasets/{repo}/{h5_file}'
    print_status('H5 source', f'remote {path} (range-read)')
    fobj = fs.open(path, 'rb')
    return h5py.File(fobj, 'r'), fobj


def _find_take(h5):
    """Return (take_group, path_str) for the first take in the file."""
    import h5py

    def rec(g, p):
        if 'take' in g:
            tk = sorted(g['take'].keys())[0]
            return g['take'][tk], f'{p}/take/{tk}'
        for k in g:
            if isinstance(g[k], h5py.Group):
                r = rec(g[k], f'{p}/{k}')
                if r:
                    return r
        return None
    return rec(h5['data'], 'data')


def _sources(take):
    """index -> (name, is_ego) from the sources group attrs."""
    sg = take['sources']
    n = int(sg.attrs['source_count'])
    out = []
    for i in range(n):
        name = sg.attrs[f'source_{i}']
        name = name.decode() if isinstance(name, bytes) else str(name)
        out.append((i, name, name in EGO_SOURCES))
    return out


# -----------------------------------------------------------------------------
# Calibration
# -----------------------------------------------------------------------------
def _quat_to_R(q):
    """Quaternion {x,y,z,w} -> 3x3 rotation matrix (no scipy dependency)."""
    x, y, z, w = q['x'], q['y'], q['z'], q['w']
    n = (x*x + y*y + z*z + w*w) ** 0.5 or 1.0
    x, y, z, w = x/n, y/n, z/n, w/n
    return np.array([
        [1-2*(y*y+z*z),   2*(x*y-z*w),   2*(x*z+y*w)],
        [2*(x*y+z*w),   1-2*(x*x+z*z),   2*(y*z-x*w)],
        [2*(x*z-y*w),     2*(y*z+x*w), 1-2*(x*x+y*y)],
    ], dtype=np.float64)


def _load_exo_calib(source_name, target_hw):
    """Fetch + parse a calibration json -> (K scaled to target_hw, w2c 4x4).

    camera_pose is the camera's pose in world (c2w): translation = center, rotation
    = orientation. We invert to w2c. Intrinsics are scaled from the 2048x1536 color
    sensor to the H5 frame size (anisotropic, since 4:3 -> 1:1).
    """
    fname = EXTERNAL_TO_CALIB.get(source_name)
    if fname is None:
        return None
    try:
        d = json.load(urllib.request.urlopen(CALIB_BASE + fname, timeout=30))['value0']
    except Exception as e:
        logger.warning(f"calib fetch failed for {source_name}: {e}")
        return None
    cp = d['color_parameters']
    fx, fy, cx, cy = cp['fov_x'], cp['fov_y'], cp['c_x'], cp['c_y']
    sw, sh = cp['width'], cp['height']
    H, W = target_hw
    sx, sy = W / sw, H / sh
    K = np.array([[fx*sx, 0, cx*sx], [0, fy*sy, cy*sy], [0, 0, 1.0]])
    pose = d['camera_pose']
    t = pose['translation']
    c2w = np.eye(4)
    c2w[:3, :3] = _quat_to_R(pose['rotation'])
    c2w[:3, 3] = [t['m00'], t['m10'], t['m20']]
    return K, w2c_from_c2w(c2w)


# -----------------------------------------------------------------------------
# Extraction
# -----------------------------------------------------------------------------
def _voxel_downsample(pts, cols, voxel):
    """Collapse points sharing a voxel -> uniform density, bounded count."""
    if len(pts) == 0 or voxel <= 0:
        return pts, cols
    keys = np.floor(pts / voxel).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return pts[idx], cols[idx]


def prepare_take(repo='ardamamur/EgoExOR', h5_file='miss_4.h5', out_dir='out',
                 data_dir='data', start=0, num=32, stride=8, fps=8.0,
                 exo_source=None, ego_source=None, pc_frames=120, voxel=0.01,
                 local_h5=None):
    status_banner('EGOEXOR', f'{repo}/{h5_file}  frames[{start}:{start+num*stride}:{stride}]')
    ensure_dir(out_dir); ensure_dir(data_dir)
    h5, fobj = _open_h5(repo, h5_file, local_h5)
    try:
        take, path = _find_take(h5)
        print_status('Take path', path)
        srcs = _sources(take)
        egos = [s for s in srcs if s[2]]
        exos = [s for s in srcs if not s[2]]
        print_status('Ego cameras', ', '.join(f'{i}:{n}' for i, n, _ in egos) or 'none')
        print_status('Exo cameras', ', '.join(f'{i}:{n}' for i, n, _ in exos) or 'none')

        # choose an exo source (prefer an externally-calibrated one) and an ego source
        def pick_exo():
            if exo_source:
                return next(s for s in exos if s[1] == exo_source)
            cal = [s for s in exos if s[1] in EXTERNAL_TO_CALIB]
            return (cal or exos)[0]
        def pick_ego():
            if ego_source:
                return next(s for s in egos if s[1] == ego_source)
            return egos[0] if egos else None
        exo = pick_exo()
        ego = pick_ego()
        print_status('Using exo', f'{exo[0]}:{exo[1]}')
        print_status('Using ego (GT)', f'{ego[0]}:{ego[1]}' if ego else 'none available')

        rgb = take['frames/rgb']
        F = rgb.shape[0]
        idxs = [i for i in range(start, min(start + num * stride, F), stride)]

        # per-frame single-camera reads keep remote transfer tiny (frames are RGB)
        exo_frames = [np.asarray(rgb[i, exo[0]]) for i in idxs]
        write_video(exo_frames, os.path.join(data_dir, 'exo.mp4'), fps=fps)
        print_status('Wrote', os.path.join(data_dir, 'exo.mp4') + f' ({len(idxs)} frames)')
        if ego:
            ego_frames = [np.asarray(rgb[i, ego[0]]) for i in idxs]
            write_video(ego_frames, os.path.join(data_dir, 'ego.mp4'), fps=fps)
            print_status('Wrote', os.path.join(data_dir, 'ego.mp4') + ' (ground-truth ego)')

        # point cloud: aggregate MANY frames spread across the whole take. The OR
        # structure is mostly static, so it accumulates into a dense scene cloud
        # (moving people ghost slightly — acceptable). Then voxel-dedup to uniform density.
        coords = take['point_cloud/coordinates']
        colors = take['point_cloud/colors']
        pc_idx = np.unique(np.linspace(0, F - 1, pc_frames).astype(int))
        pts_all, col_all = [], []
        for i in pc_idx:
            c = coords[int(i)]
            valid = np.abs(c).sum(1) > 0
            if valid.sum() == 0:
                continue
            pts_all.append(c[valid])
            col_all.append((colors[int(i)][valid] * 255).astype(np.uint8))
        if not pts_all:
            logger.warning("This take has NO non-zero point-cloud frames (e.g. "
                           "ultrasound_1). Use a MISS take, or run without "
                           "--use-provided-geometry (VGGT/monocular on data/exo.mp4).")
            points = np.zeros((0, 3), np.float32); pcolors = np.zeros((0, 3), np.uint8)
        else:
            points = np.concatenate(pts_all).astype(np.float32)
            pcolors = np.concatenate(col_all).astype(np.uint8)
            raw_n = len(points)
            points, pcolors = _voxel_downsample(points, pcolors, voxel)
            print_status('Point cloud', f'{raw_n:,} raw -> {len(points):,} after '
                         f'{voxel*100:.0f}cm voxel dedup ({len(pts_all)} frames)')

        # exo calibrations -> frustums in world frame
        H, W = rgb.shape[2], rgb.shape[3]
        extr, intr = [], []
        for i, n, _ in exos:
            cal = _load_exo_calib(n, (H, W))
            if cal is not None:
                K, w2c = cal
                intr.append(K); extr.append(w2c)
        if extr:
            cam_extr = np.stack(extr).astype(np.float32)
            cam_intr = np.stack(intr).astype(np.float32)
        else:
            cam_extr = np.eye(4)[None].astype(np.float32)
            cam_intr = np.array([[[W*0.9, 0, W/2], [0, W*0.9, H/2], [0, 0, 1]]], np.float32)
        print_status('Exo calibrations', f'{len(extr)} cameras with poses')

        npz = os.path.join(out_dir, 'provided_geometry.npz')
        np.savez(npz, points=points, colors=pcolors, cam_extrinsics=cam_extr,
                 cam_intrinsics=cam_intr, image_hw=np.array([H, W], np.int32),
                 method=np.array('provided'))
        print_status('Saved provided geometry', npz)
        print("\nNext:")
        print("  python run.py --mode upload --use-provided-geometry   # uses this cloud + GT ego")
        return npz
    finally:
        h5.close()
        if fobj is not None:
            fobj.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description="Adapt an EgoExOR take into exo2ego")
    ap.add_argument('--repo', default='ardamamur/EgoExOR')
    ap.add_argument('--h5', default='miss_4.h5', help='take file (MISS takes have point clouds)')
    ap.add_argument('--start', type=int, default=200)
    ap.add_argument('--num', type=int, default=32, help='frames to extract')
    ap.add_argument('--stride', type=int, default=8)
    ap.add_argument('--pc-frames', type=int, default=120,
                    help='point-cloud frames to aggregate across the take (density)')
    ap.add_argument('--voxel', type=float, default=0.01,
                    help='voxel size (m) for dedup; smaller = denser')
    ap.add_argument('--exo-source', default=None)
    ap.add_argument('--ego-source', default=None)
    ap.add_argument('--local-h5', default=None, help='use a downloaded .h5 instead of remote')
    args = ap.parse_args()
    prepare_take(args.repo, args.h5, start=args.start, num=args.num, stride=args.stride,
                 pc_frames=args.pc_frames, voxel=args.voxel, exo_source=args.exo_source,
                 ego_source=args.ego_source, local_h5=args.local_h5)
