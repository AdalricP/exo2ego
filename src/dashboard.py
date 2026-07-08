"""
Dashboard stage: log everything to rerun on a shared, scrubable timeline.

Logged under a single "world/" tree so the 3D scene, cameras, and images share
one coordinate frame:
  world/cloud                 the reconstructed point cloud (colored)
  world/exo_cam_{i}           static exo camera frustums (input cameras)
  world/ego_cam               the ego camera frustum, animated along its path
  world/ego_cam/image         the rendered ego frame, drawn on the frustum plane
  exo_video                   input exo frame (2D image stream)
  ego_render                  rendered ego frame (2D)
  ego_mask                    hole mask overlay (2D)
  ego_gt                      ground-truth ego frame, if available (2D, for eyeballing)

Timeline: _set_time(rr, t). The point cloud is logged once as a
static-ish entity (re-logged on live updates). Cameras + images advance per frame.

Convention: rerun Transform3D is camera-to-world (c2w); our extrinsics are w2c, so
we invert. See CLAUDE.md "rerun".
"""
import os
from typing import Optional
import numpy as np

from src.utils import status_banner, print_status, logger
from src.geometry import camera_center_from_w2c


def _lazy_rr():
    try:
        import rerun as rr
        return rr
    except ImportError as e:
        raise ImportError("rerun not installed: pip install rerun-sdk. "
                          f"Original: {e}")


def _set_time(rr, seq: int):
    """Set the 'frame' timeline position — version-safe across rerun releases.

    Older rerun (<=0.23) has set_time_sequence; newer releases removed it in favour of
    set_time(timeline, sequence=...). Support both so the pipeline runs on either."""
    if hasattr(rr, 'set_time_sequence'):
        rr.set_time_sequence("frame", seq)
    else:
        rr.set_time("frame", sequence=seq)


def _log_camera(rr, path: str, w2c: np.ndarray, K: np.ndarray, H: int, W: int,
                color=None, image: Optional[np.ndarray] = None):
    """Log one camera frustum from a w2c extrinsic (converted to c2w for rerun)."""
    R_w2c = w2c[:3, :3]
    R_c2w = R_w2c.T
    center = camera_center_from_w2c(w2c)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    kwargs = dict(width=int(W), height=int(H),
                  focal_length=[float(fx), float(fy)],
                  principal_point=[float(cx), float(cy)],
                  camera_xyz=rr.ViewCoordinates.RDF)
    pin = rr.Pinhole(**kwargs)
    rr.log(path, rr.Transform3D(translation=center.astype(np.float32),
                                mat3x3=R_c2w.astype(np.float32)), pin)
    if image is not None:
        rr.log(f"{path}/image", rr.Image(image))


def init_dashboard(app_id: str = "exo2ego", spawn: bool = True, degraded: bool = False,
                   rrd_path: Optional[str] = None):
    """Init rerun. spawn opens the live viewer; rrd_path also writes a .rrd recording
    (useful headless — open later with `rerun <file>.rrd`)."""
    rr = _lazy_rr()
    title = app_id + (" [DEGRADED: CPU/monocular fallback]" if degraded else "")
    rr.init(title, spawn=spawn)
    if rrd_path:
        rr.save(rrd_path)
        print_status('Dashboard recording', rrd_path)
    return rr


def log_scene(rr, points: np.ndarray, colors: np.ndarray,
              exo_extrinsics: np.ndarray, exo_intrinsics: np.ndarray,
              image_hw: tuple, point_radius: float = 0.01):
    """Log the static parts: point cloud + exo camera frustums (frame 0)."""
    _set_time(rr, 0)
    rr.log("world", rr.ViewCoordinates.RDF, static=True)
    rr.log("world/cloud", rr.Points3D(points.astype(np.float32),
                                      colors=colors.astype(np.uint8),
                                      radii=point_radius), static=True)
    H, W = image_hw
    for i in range(len(exo_extrinsics)):
        K = exo_intrinsics[i] if exo_intrinsics.ndim == 3 else exo_intrinsics
        _log_camera(rr, f"world/exo_cam_{i}", exo_extrinsics[i], K, H, W)


def log_frame(rr, t: int, exo_frame: Optional[np.ndarray] = None,
              ego_rgb: Optional[np.ndarray] = None, ego_mask: Optional[np.ndarray] = None,
              ego_w2c: Optional[np.ndarray] = None, ego_K: Optional[np.ndarray] = None,
              ego_hw: Optional[tuple] = None, ego_gt: Optional[np.ndarray] = None):
    """Log per-frame data at timeline position t."""
    _set_time(rr, t)
    if exo_frame is not None:
        rr.log("exo_video", rr.Image(exo_frame))
    if ego_rgb is not None:
        rr.log("ego_render", rr.Image(ego_rgb))
    if ego_mask is not None:
        rr.log("ego_mask", rr.Image(ego_mask))
    if ego_gt is not None:
        rr.log("ego_gt", rr.Image(ego_gt))
    if ego_w2c is not None and ego_K is not None and ego_hw is not None:
        H, W = ego_hw
        _log_camera(rr, "world/ego_cam", ego_w2c, ego_K, H, W, image=ego_rgb)


def run_dashboard(recon, ego_path, render, exo_frames=None, gt_frames=None,
                  app_id: str = "exo2ego", spawn: bool = True, rrd_path=None):
    """Convenience one-shot: log a full reconstructed sequence to rerun.

    recon     : ReconResult
    ego_path  : EgoPath
    render    : EgoRender
    exo_frames: optional list of exo BGR/RGB frames (for the 2D exo stream)
    gt_frames : optional list of ground-truth ego frames
    """
    degraded = (recon.method == 'monocular') or (render.backend == 'cpu')
    status_banner('DASHBOARD', f'rerun{" [DEGRADED]" if degraded else ""}')
    rr = init_dashboard(app_id, spawn=spawn, degraded=degraded, rrd_path=rrd_path)

    # scene scale -> point radius (so points are visible but not blobby)
    ext = recon.points.max(0) - recon.points.min(0)
    radius = float(np.max(ext)) * 0.0015 + 1e-4
    log_scene(rr, recon.points, recon.colors, recon.cam_extrinsics,
              recon.cam_intrinsics, recon.image_hw, point_radius=radius)

    T = len(ego_path.extrinsics)
    for t in range(T):
        exo = exo_frames[min(t, len(exo_frames) - 1)] if exo_frames else None
        if exo is not None and exo.shape[-1] == 3:
            exo = exo[..., ::-1]  # BGR->RGB for display
        gt = gt_frames[min(t, len(gt_frames) - 1)] if gt_frames else None
        if gt is not None and gt.shape[-1] == 3:
            gt = gt[..., ::-1]
        log_frame(rr, t, exo_frame=exo, ego_rgb=render.rgb[t], ego_mask=render.masks[t],
                  ego_w2c=ego_path.extrinsics[t], ego_K=ego_path.intrinsics[t],
                  ego_hw=ego_path.image_hw, ego_gt=gt)

    print_status('Logged frames', f'{T}')
    print_status('Degraded mode', str(degraded))
    return rr
