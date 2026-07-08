"""
Geometry helpers — coordinate conventions, projection, unprojection, camera paths.

CONVENTION (locked, see CLAUDE.md):
  - All extrinsics / viewmats are WORLD-TO-CAMERA (w2c), 4x4.
  - Camera axes are OpenCV: +x right, +y down, +z forward (into the scene).
  - A point X_world maps to camera space via X_cam = R @ X_world + t, where
    [R|t] are the top-left 3x3 and last column of the w2c matrix.
  - Pixel projection: u = fx * Xc/Zc + cx ;  v = fy * Yc/Zc + cy   (Zc > 0 visible).
"""
from typing import Tuple
import numpy as np


def look_at_c2w(eye: np.ndarray, target: np.ndarray, up: np.ndarray = None) -> np.ndarray:
    """Build a camera-to-world (c2w) 4x4 with OpenCV axes.

    The camera looks from `eye` toward `target`; +z points at the target.
    Returns c2w (camera->world). Invert with w2c_from_c2w for rendering.
    """
    eye = np.asarray(eye, dtype=np.float64).reshape(3)
    target = np.asarray(target, dtype=np.float64).reshape(3)
    if up is None:
        up = np.array([0.0, -1.0, 0.0])  # OpenCV: +y is down, so "up" world is -y
    up = np.asarray(up, dtype=np.float64).reshape(3)

    z = target - eye
    nz = np.linalg.norm(z)
    if nz < 1e-9:
        z = np.array([0.0, 0.0, 1.0])
    else:
        z = z / nz
    x = np.cross(up, z)
    nx = np.linalg.norm(x)
    if nx < 1e-9:
        # up nearly parallel to z; pick an arbitrary orthogonal axis
        x = np.cross(np.array([1.0, 0.0, 0.0]), z)
        nx = np.linalg.norm(x)
    x = x / nx
    y = np.cross(z, x)

    c2w = np.eye(4)
    c2w[:3, 0] = x
    c2w[:3, 1] = y
    c2w[:3, 2] = z
    c2w[:3, 3] = eye
    return c2w


def w2c_from_c2w(c2w: np.ndarray) -> np.ndarray:
    """Invert a c2w (camera->world) into w2c (world->camera)."""
    c2w = np.asarray(c2w, dtype=np.float64)
    R = c2w[:3, :3]
    t = c2w[:3, 3]
    w2c = np.eye(4)
    w2c[:3, :3] = R.T
    w2c[:3, 3] = -R.T @ t
    return w2c


def camera_center_from_w2c(w2c: np.ndarray) -> np.ndarray:
    """World-space camera center from a w2c matrix: C = -R^T t."""
    w2c = np.asarray(w2c, dtype=np.float64)
    R = w2c[:3, :3]
    t = w2c[:3, 3]
    return -R.T @ t


def project_points(points_world: np.ndarray, w2c: np.ndarray, K: np.ndarray
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project Nx3 world points into a camera.

    Returns (uv [N,2] float, depth [N] = Zc, valid [N] bool where Zc>0).
    """
    points_world = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    w2c = np.asarray(w2c, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)

    N = len(points_world)
    homog = np.concatenate([points_world, np.ones((N, 1))], axis=1)  # [N,4]
    cam = (w2c @ homog.T).T[:, :3]  # [N,3] in camera space
    Zc = cam[:, 2]
    valid = Zc > 1e-6
    # avoid divide-by-zero; invalid handled by mask
    Zc_safe = np.where(valid, Zc, 1.0)
    uv = np.empty((N, 2))
    uv[:, 0] = K[0, 0] * cam[:, 0] / Zc_safe + K[0, 2]
    uv[:, 1] = K[1, 1] * cam[:, 1] / Zc_safe + K[1, 2]
    return uv, Zc, valid


def unproject_depth(depth: np.ndarray, K: np.ndarray, c2w: np.ndarray = None
                    ) -> np.ndarray:
    """Unproject an HxW depth map to world (or camera, if c2w is None) points.

    depth: HxW metric/relative z (camera +z). Returns [H*W, 3].
    """
    depth = np.asarray(depth, dtype=np.float64)
    H, W = depth.shape
    K = np.asarray(K, dtype=np.float64)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    us, vs = np.meshgrid(np.arange(W), np.arange(H))
    z = depth
    x = (us - cx) * z / fx
    y = (vs - cy) * z / fy
    pts_cam = np.stack([x, y, z], axis=-1).reshape(-1, 3)

    if c2w is None:
        return pts_cam
    c2w = np.asarray(c2w, dtype=np.float64)
    homog = np.concatenate([pts_cam, np.ones((len(pts_cam), 1))], axis=1)
    pts_world = (c2w @ homog.T).T[:, :3]
    return pts_world


def median_nn_distance(points: np.ndarray, sample: int = 2000) -> float:
    """Rough median nearest-neighbor distance — used to size splats from points.

    Subsamples for speed; brute-force pairwise on the sample.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    n = len(points)
    if n < 2:
        return 1.0
    if n > sample:
        idx = np.linspace(0, n - 1, sample).astype(int)
        pts = points[idx]
    else:
        pts = points
    # pairwise distances on the (small) sample
    d2 = np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=-1)
    np.fill_diagonal(d2, np.inf)
    nn = np.sqrt(np.min(d2, axis=1))
    med = float(np.median(nn))
    return med if np.isfinite(med) and med > 0 else 1.0
