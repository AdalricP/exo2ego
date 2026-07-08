"""
Reconstruct stage: produce a world-frame point cloud + per-camera K,[R|t].

Three paths:
  - 'vggt'      : feed-forward multi-view reconstruction (needs CUDA, real parallax).
  - 'monocular' : Depth-Anything-V2 on a reference frame -> 2.5D cloud (always works,
                  runs on CPU/MPS). Single camera at world origin.
  - 'provided'  : load Ego-Exo4D poses + scene cloud directly (--use-provided-geometry).
                  STUB until the dataset license lands; raises a clear error for now.

Output contract (saved to out/reconstruction.npz, loadable via load_reconstruction):
  points       : [N,3] float32   world-frame point cloud
  colors       : [N,3] uint8     per-point RGB
  cam_extrinsics: [C,4,4] float32 WORLD-TO-CAMERA (w2c) for each input/exo camera
  cam_intrinsics: [C,3,3] float32 pixel intrinsics per camera
  image_hw     : [2] int         (H, W) the cameras were calibrated against
  method       : str             'vggt' | 'monocular' | 'provided'
"""
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import cv2

from src.utils import (status_banner, print_status, ensure_dir,
                       estimate_camera_intrinsics, save_point_cloud_ply, logger)
from src.geometry import unproject_depth


@dataclass
class ReconResult:
    points: np.ndarray          # [N,3] world points
    colors: np.ndarray          # [N,3] uint8
    cam_extrinsics: np.ndarray  # [C,4,4] w2c
    cam_intrinsics: np.ndarray  # [C,3,3]
    image_hw: tuple             # (H, W)
    method: str

    def assert_valid(self):
        """Fail loudly + diagnostically if the reconstruction collapsed."""
        n = len(self.points)
        assert n > 0, "Reconstruction produced ZERO points — reconstruction failed."
        finite = np.isfinite(self.points).all(axis=1)
        assert finite.any(), "All points are non-finite (NaN/Inf) — degenerate."
        pts = self.points[finite]
        extent = pts.max(axis=0) - pts.min(axis=0)
        max_extent = float(np.max(extent))
        assert max_extent > 1e-4, (
            f"Point cloud has near-zero extent ({max_extent:.2e}) — collapsed to a "
            f"point/plane. Likely no parallax or a degenerate solve.")
        # warn (don't fail) on suspiciously few points
        if n < 500:
            logger.warning(f"Only {n} points reconstructed — sparse; render may be holey.")


# -----------------------------------------------------------------------------
# Save / load
# -----------------------------------------------------------------------------
def save_reconstruction(result: ReconResult, output_dir: str = 'out'):
    ensure_dir(output_dir)
    npz_path = os.path.join(output_dir, 'reconstruction.npz')
    np.savez(
        npz_path,
        points=result.points.astype(np.float32),
        colors=result.colors.astype(np.uint8),
        cam_extrinsics=result.cam_extrinsics.astype(np.float32),
        cam_intrinsics=result.cam_intrinsics.astype(np.float32),
        image_hw=np.array(result.image_hw, dtype=np.int32),
        method=np.array(result.method),
    )
    ply_path = os.path.join(output_dir, 'point_cloud.ply')
    save_point_cloud_ply(result.points, result.colors, ply_path)
    print_status('Reconstruction saved', npz_path)
    print_status('Point cloud (PLY)', ply_path)
    return npz_path


def load_reconstruction(output_dir: str = 'out') -> ReconResult:
    npz_path = os.path.join(output_dir, 'reconstruction.npz')
    d = np.load(npz_path, allow_pickle=True)
    return ReconResult(
        points=d['points'],
        colors=d['colors'],
        cam_extrinsics=d['cam_extrinsics'],
        cam_intrinsics=d['cam_intrinsics'],
        image_hw=tuple(int(x) for x in d['image_hw']),
        method=str(d['method']),
    )


# -----------------------------------------------------------------------------
# Parallax detection — decide vggt vs monocular when method='auto'
# -----------------------------------------------------------------------------
def estimate_parallax(frames: List[np.ndarray], max_pairs: int = 6) -> float:
    """Median feature-displacement (in px) between spread-out frame pairs.

    Low value => little/no camera motion => no triangulation possible => monocular.
    Crude but enough to pick a path and to WARN on static single-camera footage.
    """
    if len(frames) < 2:
        return 0.0
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    idxs = np.linspace(0, len(frames) - 1, min(max_pairs + 1, len(frames))).astype(int)
    disps = []
    for a, b in zip(idxs[:-1], idxs[1:]):
        p0 = cv2.goodFeaturesToTrack(gray[a], maxCorners=200, qualityLevel=0.01,
                                     minDistance=7)
        if p0 is None:
            continue
        p1, st, _ = cv2.calcOpticalFlowPyrLK(gray[a], gray[b], p0, None)
        if p1 is None or st is None:
            continue
        good = st.flatten() == 1
        if good.sum() == 0:
            continue
        d = np.linalg.norm((p1[good] - p0[good]).reshape(-1, 2), axis=1)
        disps.append(np.median(d))
    return float(np.median(disps)) if disps else 0.0


# -----------------------------------------------------------------------------
# VGGT path
# -----------------------------------------------------------------------------
def _reconstruct_vggt(frame_paths: List[str], device: str) -> ReconResult:
    """Feed-forward multi-view reconstruction via VGGT. Verified API (CLAUDE.md)."""
    import torch
    try:
        from vggt.models.vggt import VGGT
        from vggt.utils.load_fn import load_and_preprocess_images
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        from vggt.utils.geometry import unproject_depth_map_to_point_map
    except ImportError as e:
        raise ImportError(
            "VGGT not installed. Run setup.sh (clones + pip installs it). "
            f"Original error: {e}")

    dtype = torch.bfloat16 if (device == 'cuda' and
                               torch.cuda.get_device_capability()[0] >= 8) else torch.float16

    logger.info("Loading VGGT-1B (downloads from HF on first run)...")
    model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
    images = load_and_preprocess_images(frame_paths).to(device)  # [S,3,H,W]

    with torch.no_grad():
        amp = torch.cuda.amp.autocast(dtype=dtype) if device == 'cuda' else _nullctx()
        with amp:
            preds = model(images)

    # pose_enc -> extrinsics (w2c) + intrinsics
    img_hw = images.shape[-2:]
    extr, intr = pose_encoding_to_extri_intri(preds["pose_enc"], img_hw)
    extr = extr.squeeze(0).float().cpu().numpy()   # [S,3,4] or [S,4,4]
    intr = intr.squeeze(0).float().cpu().numpy()   # [S,3,3]
    depth = preds["depth"].squeeze(0).float().cpu().numpy()        # [S,H,W,1] or [S,H,W]

    # world points from depth + cameras
    world_pts = unproject_depth_map_to_point_map(
        preds["depth"].squeeze(0), torch.as_tensor(extr), torch.as_tensor(intr))
    world_pts = np.asarray(world_pts).reshape(-1, 3)

    imgs_np = (images.permute(0, 2, 3, 1).float().cpu().numpy() * 255).astype(np.uint8)
    colors = imgs_np.reshape(-1, 3)

    # confidence filtering if available
    conf = preds.get("depth_conf", None)
    if conf is not None:
        c = conf.squeeze(0).float().cpu().numpy().reshape(-1)
        keep = c > np.percentile(c, 30)
        world_pts, colors = world_pts[keep], colors[keep]

    extr44 = _to_44(extr)
    return ReconResult(world_pts.astype(np.float32), colors.astype(np.uint8),
                       extr44.astype(np.float32), intr.astype(np.float32),
                       (int(img_hw[0]), int(img_hw[1])), 'vggt')


# -----------------------------------------------------------------------------
# Monocular fallback (Depth-Anything-V2)
# -----------------------------------------------------------------------------
def _reconstruct_monocular(frames: List[np.ndarray], K: Optional[np.ndarray],
                          device: str, encoder: str = 'vits',
                          z_near: float = 0.5, z_far: float = 4.0) -> ReconResult:
    """2.5D cloud from one reference frame. Reference camera sits at world origin.

    DA-V2 returns RELATIVE (disparity-like, larger=nearer) depth. We normalize and
    map to an arbitrary [z_near, z_far] so nearer pixels get smaller z, then unproject.
    Not metric — just a coherent 2.5D scene so SOMETHING renders.
    """
    import torch
    da_root = os.path.join(os.path.dirname(__file__), '..', 'third_party', 'Depth-Anything-V2')
    if os.path.isdir(da_root):
        sys.path.insert(0, os.path.abspath(da_root))
    try:
        from depth_anything_v2.dpt import DepthAnythingV2
    except ImportError as e:
        raise ImportError(
            "Depth-Anything-V2 not installed. Run setup.sh. "
            f"Original error: {e}")

    configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
    }
    ckpt = os.path.join(os.path.dirname(__file__), '..', 'checkpoints',
                        f'depth_anything_v2_{encoder}.pth')
    model = DepthAnythingV2(**configs[encoder])
    if os.path.isfile(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location='cpu'))
    else:
        logger.warning(f"DA-V2 checkpoint missing ({ckpt}); using random weights "
                       "(garbage depth). Run setup.sh to fix.")
    model = model.to(device).eval()

    ref = frames[len(frames) // 2]              # middle frame as reference
    H, W = ref.shape[:2]
    if K is None:
        K = estimate_camera_intrinsics(H, W)

    depth_rel = model.infer_image(ref)          # HxW relative depth
    dmin, dmax = float(depth_rel.min()), float(depth_rel.max())
    dnorm = (depth_rel - dmin) / (dmax - dmin + 1e-9)
    z = z_near + (1.0 - dnorm) * (z_far - z_near)   # nearer (large rel) -> small z

    # reference camera at world origin: c2w = identity -> w2c = identity
    pts_world = unproject_depth(z, K, c2w=np.eye(4))     # [H*W,3]
    colors = cv2.cvtColor(ref, cv2.COLOR_BGR2RGB).reshape(-1, 3)

    # drop degenerate far-plane pixels (sky etc.) optionally — keep all for now
    extr = np.eye(4)[None]                # one camera (origin)
    return ReconResult(pts_world.astype(np.float32), colors.astype(np.uint8),
                       extr.astype(np.float32), K[None].astype(np.float32),
                       (H, W), 'monocular')


def _load_provided_geometry(output_dir: str) -> ReconResult:
    """Load a provided scene cloud + exo calibration bundle.

    Produced by data_egoexor.py (EgoExOR, available now) as out/provided_geometry.npz,
    or by data.py once Ego-Exo4D lands. Skips reconstruction entirely so you can
    isolate "is my ego placement + render correct" from "is my reconstruction correct".
    """
    npz = os.path.join(output_dir, 'provided_geometry.npz')
    if not os.path.isfile(npz):
        raise FileNotFoundError(
            f"No provided geometry at {npz}. Generate it first, e.g.:\n"
            "    python data_egoexor.py --h5 miss_4.h5      (EgoExOR, no license)\n"
            "then re-run with --use-provided-geometry.")
    d = np.load(npz, allow_pickle=True)
    return ReconResult(
        points=d['points'], colors=d['colors'],
        cam_extrinsics=d['cam_extrinsics'], cam_intrinsics=d['cam_intrinsics'],
        image_hw=tuple(int(x) for x in d['image_hw']), method='provided')


# -----------------------------------------------------------------------------
# Helpers + public entrypoint
# -----------------------------------------------------------------------------
class _nullctx:
    def __enter__(self): return None
    def __exit__(self, *a): return False


def _to_44(extr: np.ndarray) -> np.ndarray:
    """Coerce [S,3,4] (or [S,4,4]) extrinsics to [S,4,4]."""
    extr = np.asarray(extr)
    if extr.shape[-2:] == (4, 4):
        return extr
    S = extr.shape[0]
    out = np.tile(np.eye(4), (S, 1, 1))
    out[:, :3, :4] = extr
    return out


def reconstruct(frames: List[np.ndarray], frame_paths: Optional[List[str]] = None,
                output_dir: str = 'out', method: str = 'auto',
                K: Optional[np.ndarray] = None, use_provided_geometry: bool = False,
                device: Optional[str] = None, parallax_thresh: float = 6.0,
                save: bool = True) -> ReconResult:
    """Reconstruct a world-frame point cloud. Dispatches vggt / monocular / provided."""
    status_banner('RECONSTRUCT', f'method={method}'
                  + (' (--use-provided-geometry)' if use_provided_geometry else ''))

    if device is None:
        device = _auto_device()
    print_status('Device', device)

    if use_provided_geometry:
        result = _load_provided_geometry(output_dir)
        result.assert_valid()
        if save:
            save_reconstruction(result, output_dir)
        return result

    # decide whether VGGT is wanted (explicitly, or via parallax under 'auto')
    want_vggt = (method == 'vggt')
    if method == 'auto':
        px = estimate_parallax(frames)
        print_status('Estimated parallax (px)', f'{px:.1f}')
        want_vggt = px >= parallax_thresh
        if not want_vggt:
            print_status('Decision', 'LOW parallax -> monocular 2.5D fallback')
    elif method == 'monocular':
        want_vggt = False
    elif method != 'vggt':
        raise ValueError(f"Unknown reconstruction method: {method}")

    # VGGT needs CUDA — run it locally if we have a GPU, else offload to a RunPod box
    # over HTTP (src.remote), else fall back to the always-works monocular path.
    if want_vggt:
        from src.remote import remote_available, remote_reconstruct
        if frame_paths is None:
            raise ValueError("VGGT path needs frame_paths (image files on disk).")
        if device == 'cuda':
            print_status('Decision', 'VGGT locally (CUDA present)')
            result = _reconstruct_vggt(frame_paths, device)
        elif remote_available('vggt'):
            print_status('Decision', 'VGGT on RunPod (remote CUDA)')
            result = remote_reconstruct(frame_paths, method='vggt')
        elif method == 'vggt':
            from src.remote import explain_unavailable
            raise RuntimeError(
                "VGGT needs a CUDA GPU and none is reachable: "
                + explain_unavailable('vggt')
                + "  (Or pass --method monocular to reconstruct locally on CPU.)")
        else:  # auto wanted VGGT but neither local CUDA nor remote is available
            print_status('Decision', 'Parallax OK but no CUDA/RunPod -> monocular fallback')
            result = _reconstruct_monocular(frames, K, device)
    else:
        result = _reconstruct_monocular(frames, K, device)

    print_status('Method used', result.method)
    print_status('Points', f'{len(result.points):,}')
    print_status('Cameras', f'{len(result.cam_extrinsics)}')
    result.assert_valid()
    if save:
        save_reconstruction(result, output_dir)
    return result


def _auto_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return 'cuda'
        if torch.backends.mps.is_available():
            return 'mps'
    except Exception:
        pass
    return 'cpu'


if __name__ == '__main__':
    from src.utils import sample_frames
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('input')
    ap.add_argument('--output-dir', default='out')
    ap.add_argument('--method', default='auto', choices=['auto', 'vggt', 'monocular'])
    ap.add_argument('--stride', type=int, default=8)
    ap.add_argument('--frames', type=int, default=24)
    args = ap.parse_args()

    frames = sample_frames(args.input, stride=args.stride, max_frames=args.frames)
    # save frame files for the vggt path
    fdir = ensure_dir(os.path.join(args.output_dir, 'frames'))
    paths = []
    for i, f in enumerate(frames):
        p = os.path.join(str(fdir), f'frame_{i:06d}.png')
        cv2.imwrite(p, f); paths.append(p)
    reconstruct(frames, paths, args.output_dir, args.method)
