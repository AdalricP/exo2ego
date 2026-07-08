"""
Ego camera stage: author a virtual first-person camera path IN THE WORLD FRAME.

FRAME CONVENTION (see CLAUDE.md / geometry.py):
  Poses are authored as camera-to-world (c2w) via look_at_c2w(eye, target), then
  returned ALSO as world-to-camera (w2c) for the renderer. The exported list is
  w2c 4x4 matrices — the SAME convention as the reconstruction's cam_extrinsics,
  so ego and scene live in one coordinate frame.

Pluggable: `ego_path(...)` dispatches on `mode`. Default heuristic locates the
action (densest point cluster / centroid), places the camera in front of & slightly
above it looking at the action, and sweeps a short smooth arc. `--use-gt-ego` loads
real Ego-Exo4D ego poses instead (stub until the dataset lands).
"""
import os
from dataclasses import dataclass
from typing import Optional
import numpy as np

from src.utils import status_banner, print_status, estimate_camera_intrinsics, logger
from src.geometry import look_at_c2w, w2c_from_c2w, camera_center_from_w2c


@dataclass
class EgoPath:
    extrinsics: np.ndarray   # [T,4,4] w2c
    intrinsics: np.ndarray   # [T,3,3]
    image_hw: tuple          # (H, W) the ego frames are rendered at
    look_at: np.ndarray      # [3] world target the path orbits
    mode: str


def _action_center(points: np.ndarray, percentile_trim: float = 5.0) -> np.ndarray:
    """Robust 'where is the action' estimate: trimmed centroid of the densest region.

    Trims outliers per-axis, then takes the centroid. Good enough to aim a camera.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1)]
    lo = np.percentile(pts, percentile_trim, axis=0)
    hi = np.percentile(pts, 100 - percentile_trim, axis=0)
    inl = np.all((pts >= lo) & (pts <= hi), axis=1)
    core = pts[inl] if inl.sum() > 10 else pts
    return core.mean(axis=0)


def _scene_scale(points: np.ndarray, center: np.ndarray) -> float:
    """Characteristic scene radius — used to set camera offset distance."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1)]
    d = np.linalg.norm(pts - center, axis=1)
    return float(np.percentile(d, 60)) or 1.0


def heuristic_ego_path(points: np.ndarray, image_hw: tuple, num_frames: int = 48,
                       offset_scale: float = 0.9, height_scale: float = 0.15,
                       arc_deg: float = 30.0, fov: float = 60.0,
                       look_at: Optional[np.ndarray] = None,
                       exo_extrinsics: Optional[np.ndarray] = None) -> EgoPath:
    """Place the ego camera near the exo viewpoint, looking at the action, sweep an arc.

    The "facing" direction is the exo-camera -> action vector (robust + physically
    right for a first-person view), NOT a PCA axis of the point cloud (which is unstable
    for a single-view 2.5D "curtain" and can aim the camera edge-on -> all holes).
    The ego sits a fraction of the camera->action distance in front of the exo camera,
    so the reconstructed surface fills the frame; holes appear only as it parallax-sweeps.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    center = _action_center(points) if look_at is None else np.asarray(look_at, float)
    radius = _scene_scale(points, center)

    # anchor: where the exo camera(s) are, and which way they face the action
    if exo_extrinsics is not None and len(exo_extrinsics) > 0:
        cam_centers = np.stack([camera_center_from_w2c(e) for e in exo_extrinsics])
        cam_center = cam_centers.mean(axis=0)
    else:
        cam_center = center - np.array([0.0, 0.0, radius])  # fallback: in front along -z
    to_scene = center - cam_center
    dist_cs = np.linalg.norm(to_scene)
    facing = to_scene / dist_cs if dist_cs > 1e-6 else np.array([0.0, 0.0, 1.0])
    up_world = np.array([0.0, -1.0, 0.0])      # OpenCV up = -y

    # ego stands between the exo camera and the action (close to the reference view so
    # the 2.5D surface covers the frame), lifted slightly. offset_scale in [0,1] of the
    # camera->action distance measured back from the action center.
    dist = np.clip(offset_scale, 0.05, 0.98) * dist_cs + 1e-3
    height = height_scale * radius

    H, W = image_hw
    K = estimate_camera_intrinsics(H, W, fov=fov)

    extr, intr = [], []
    half = np.radians(arc_deg) / 2.0
    # single-frame path (live mode) -> centered pose; otherwise sweep the arc
    angles = np.array([0.0]) if num_frames == 1 else np.linspace(-half, half, num_frames)
    # build an orthonormal frame around `facing` to rotate the eye position in
    tangent = np.cross(up_world, facing)
    if np.linalg.norm(tangent) < 1e-6:
        tangent = np.array([1.0, 0.0, 0.0])
    tangent /= np.linalg.norm(tangent)

    for a in angles:
        dir_vec = np.cos(a) * facing + np.sin(a) * tangent
        eye = center - dir_vec * dist + up_world * height
        c2w = look_at_c2w(eye, center, up=up_world)
        extr.append(w2c_from_c2w(c2w))
        intr.append(K)

    return EgoPath(np.stack(extr).astype(np.float32),
                   np.stack(intr).astype(np.float32),
                   (int(H), int(W)), center.astype(np.float32), 'heuristic')


def _load_gt_ego(pose_path: str, image_hw: tuple) -> EgoPath:
    """Load ground-truth ego poses from an npz (extrinsics w2c + intrinsics + image_hw).

    Produced by tests/make_synthetic.py (known synthetic ego path) or, once the
    Ego-Exo4D license lands, by data.py from the take's real ego trajectory. Rendering
    from these GT poses lets us compare ego-predicted (our reconstruction) against
    ego-true at the SAME viewpoint.
    """
    if not pose_path or not os.path.isfile(pose_path):
        raise FileNotFoundError(
            f"--use-gt-ego needs an ego pose file. Got: {pose_path!r}.\n"
            "Generate a synthetic pair: python tests/make_synthetic.py "
            "--out data/synth_exo.mp4  (writes data/synth_ego_pose.npz), then pass "
            "--gt-ego-pose data/synth_ego_pose.npz.")
    d = np.load(pose_path, allow_pickle=True)
    extr = d['extrinsics'].astype(np.float32)
    intr = d['intrinsics'].astype(np.float32)
    hw = tuple(int(x) for x in d['image_hw']) if 'image_hw' in d else image_hw
    return EgoPath(extr, intr, hw, extr.mean(0)[:3, 3].astype(np.float32), 'gt')


def ego_path(points: np.ndarray, image_hw: tuple, mode: str = 'heuristic',
             num_frames: int = 48, use_gt_ego: bool = False,
             output_dir: str = 'out', exo_extrinsics: Optional[np.ndarray] = None,
             gt_ego_pose: Optional[str] = None, **kwargs) -> EgoPath:
    """Public entrypoint. Dispatches heuristic vs GT ego."""
    status_banner('EGO CAMERA', f'mode={"gt" if use_gt_ego else mode}, frames={num_frames}')
    if use_gt_ego:
        path = _load_gt_ego(gt_ego_pose, image_hw)
    else:
        path = heuristic_ego_path(points, image_hw, num_frames=num_frames,
                                  exo_extrinsics=exo_extrinsics, **kwargs)
    print_status('Ego frames', f'{len(path.extrinsics)}')
    print_status('Look-at (world)', np.array2string(path.look_at, precision=2))
    print_status('Render size', f'{path.image_hw[1]}x{path.image_hw[0]}')
    return path
