"""
Render-ego stage: rasterize the world-frame scene from each ego pose.

Two backends, auto-selected:
  - 'gsplat' : CUDA Gaussian rasterizer (high quality). Converts the point cloud to
               isotropic Gaussians (identity rot, NN-sized scale, opacity 1) since
               gsplat renders Gaussians, not raw points. Verified API in CLAUDE.md.
  - 'cpu'    : pure-numpy z-buffer point splatter. Always works (no CUDA), so the
               pipeline produces SOMETHING to render on a Mac/CPU box. Lower quality.

Per ego frame we emit: RGB, depth, alpha (coverage). The hole mask is
  holes = (alpha < alpha_thresh) OR (depth invalid),
then morphologically closed + slightly dilated (clean binary mask for the fill stage).

Outputs under out/ego/:
  rgb_000000.png ... (rendered, holes shown black)
  mask_000000.png ... (255 = hole)
  depth_000000.npy ...
  ego_raw.mp4        (holes tinted magenta for visual sanity)
"""
import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import cv2

from src.utils import status_banner, print_status, ensure_dir, logger, write_video
from src.geometry import project_points, median_nn_distance


@dataclass
class EgoRender:
    rgb: np.ndarray      # [T,H,W,3] uint8 (holes = black)
    depth: np.ndarray    # [T,H,W] float32 (0 = no hit)
    alpha: np.ndarray    # [T,H,W] float32 coverage in [0,1]
    masks: np.ndarray    # [T,H,W] uint8 (255 = hole to fill)
    backend: str


# -----------------------------------------------------------------------------
# Backend selection
# -----------------------------------------------------------------------------
def _gsplat_available() -> bool:
    try:
        import torch
        import gsplat  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


# -----------------------------------------------------------------------------
# CPU z-buffer point splatter (always works)
# -----------------------------------------------------------------------------
def _disk_offsets(r: int):
    """Pixel offsets within a disk of radius r (cached per r)."""
    if r <= 0:
        return [(0, 0)]
    return [(dx, dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1)
            if dx * dx + dy * dy <= r * r]


def _render_cpu(points: np.ndarray, colors: np.ndarray, extrinsics: np.ndarray,
                K: np.ndarray, H: int, W: int, splat_world_size: float = None,
                max_radius: int = 3) -> EgoRender:
    """Z-buffer point splatter with DEPTH-ADAPTIVE footprints.

    Each point is a small world-space disk of radius `splat_world_size`; its on-screen
    pixel radius is ~ fx * size / depth, so near points get larger splats (filling the
    gaps you see up close) and far points stay crisp. Fixed-radius splatting can't do
    both at once — that's what made the render dotty. Sized from the cloud's median
    nearest-neighbour distance if not given.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    colors = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
    T = len(extrinsics)
    fx = float(K[0, 0])
    if splat_world_size is None:
        splat_world_size = median_nn_distance(points) * 1.5
    offsets_cache = {r: _disk_offsets(r) for r in range(max_radius + 1)}

    rgb_out = np.zeros((T, H, W, 3), np.uint8)
    depth_out = np.zeros((T, H, W), np.float32)
    alpha_out = np.zeros((T, H, W), np.float32)

    for t in range(T):
        uv, depth, valid = project_points(points, extrinsics[t], K)
        u = np.round(uv[:, 0]).astype(np.int64)
        v = np.round(uv[:, 1]).astype(np.int64)
        # per-point pixel radius from depth (projected world disk size)
        with np.errstate(divide='ignore', invalid='ignore'):
            rpix = splat_world_size * fx / np.maximum(depth, 1e-6)
        rpix = np.clip(np.round(rpix), 0, max_radius).astype(np.int64)
        rpix[~valid] = 0

        # Expand all points across their (per-point) footprints into ONE array, then a
        # single z-buffer pass (so the nearest point always wins each pixel).
        flats, ds, cs = [], [], []
        for rv in range(max_radius + 1):
            sel = valid & (rpix == rv)
            if not sel.any():
                continue
            u0, v0, d0, c0 = u[sel], v[sel], depth[sel], colors[sel]
            for (dx, dy) in offsets_cache[rv]:
                uu = u0 + dx
                vv = v0 + dy
                m = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
                if not m.any():
                    continue
                flats.append(vv[m] * W + uu[m])
                ds.append(d0[m])
                cs.append(c0[m])

        zbuf = np.full(H * W, np.inf, np.float64)
        cbuf = np.zeros((H * W, 3), np.uint8)
        if flats:
            flat = np.concatenate(flats)
            d = np.concatenate(ds)
            c = np.concatenate(cs)
            order = np.argsort(-d)              # far->near so nearest lands last (wins)
            cbuf[flat[order]] = c[order]
            np.minimum.at(zbuf, flat, d)        # unbuffered min handles dup pixels

        hit = np.isfinite(zbuf)
        depth_out[t] = np.where(hit, zbuf, 0.0).reshape(H, W).astype(np.float32)
        alpha_out[t] = hit.reshape(H, W).astype(np.float32)
        rgb_out[t] = cbuf.reshape(H, W, 3)

    masks = _compute_hole_masks(alpha_out, depth_out)
    return EgoRender(rgb_out, depth_out, alpha_out, masks, 'cpu')


# -----------------------------------------------------------------------------
# gsplat backend (CUDA)
# -----------------------------------------------------------------------------
def _render_gsplat(points: np.ndarray, colors: np.ndarray, extrinsics: np.ndarray,
                   K: np.ndarray, H: int, W: int) -> EgoRender:
    import torch
    from gsplat import rasterization

    device = 'cuda'
    means = torch.as_tensor(points, dtype=torch.float32, device=device)
    N = means.shape[0]
    rgb = torch.as_tensor(colors, dtype=torch.float32, device=device) / 255.0

    scale = max(median_nn_distance(points), 1e-4)
    scales = torch.full((N, 3), scale, dtype=torch.float32, device=device)
    quats = torch.zeros((N, 4), dtype=torch.float32, device=device)
    quats[:, 0] = 1.0  # identity rotation (wxyz)
    opacities = torch.ones((N,), dtype=torch.float32, device=device)

    Ks = torch.as_tensor(K, dtype=torch.float32, device=device)[None]  # [1,3,3]

    T = len(extrinsics)
    rgb_out = np.zeros((T, H, W, 3), np.uint8)
    depth_out = np.zeros((T, H, W), np.float32)
    alpha_out = np.zeros((T, H, W), np.float32)

    for t in range(T):
        viewmat = torch.as_tensor(extrinsics[t], dtype=torch.float32, device=device)[None]
        out_colors, out_alphas, _ = rasterization(
            means, quats, scales, opacities, rgb,
            viewmat, Ks, W, H, render_mode='RGB+ED',
        )
        # out_colors [1,H,W,4] -> RGB + expected depth ; out_alphas [1,H,W,1]
        oc = out_colors[0].detach().cpu().numpy()
        rgb_out[t] = np.clip(oc[..., :3] * 255.0, 0, 255).astype(np.uint8)
        depth_out[t] = oc[..., 3].astype(np.float32)
        alpha_out[t] = out_alphas[0, ..., 0].detach().cpu().numpy().astype(np.float32)

    masks = _compute_hole_masks(alpha_out, depth_out)
    return EgoRender(rgb_out, depth_out, alpha_out, masks, 'gsplat')


# -----------------------------------------------------------------------------
# Hole mask
# -----------------------------------------------------------------------------
def _compute_hole_masks(alpha: np.ndarray, depth: np.ndarray,
                        alpha_thresh: float = 0.5, close_k: int = 5,
                        dilate_k: int = 3) -> np.ndarray:
    """Binary hole mask: low coverage or invalid depth. Morph close + dilate."""
    T = len(alpha)
    masks = np.zeros_like(alpha, dtype=np.uint8)
    ck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    dk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_k, dilate_k))
    for t in range(T):
        hole = (alpha[t] < alpha_thresh) | ~np.isfinite(depth[t]) | (depth[t] <= 0)
        m = (hole.astype(np.uint8)) * 255
        # close small specks of coverage inside holes, then dilate the hole slightly
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ck)
        m = cv2.dilate(m, dk)
        masks[t] = m
    return masks


# -----------------------------------------------------------------------------
# IO + public entrypoint
# -----------------------------------------------------------------------------
def save_ego_render(render: EgoRender, output_dir: str = 'out', fps: float = 12.0):
    ego_dir = ensure_dir(os.path.join(output_dir, 'ego'))
    T, H, W = render.depth.shape
    for t in range(T):
        cv2.imwrite(os.path.join(str(ego_dir), f'rgb_{t:06d}.png'),
                    cv2.cvtColor(render.rgb[t], cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(str(ego_dir), f'mask_{t:06d}.png'), render.masks[t])
        np.save(os.path.join(str(ego_dir), f'depth_{t:06d}.npy'), render.depth[t])

    # ego_raw.mp4 with holes tinted magenta for visual sanity
    vid_path = os.path.join(output_dir, 'ego_raw.mp4')
    raw_frames = []
    for t in range(T):
        frame = render.rgb[t].copy()
        frame[render.masks[t] > 0] = (255, 0, 255)  # magenta holes (RGB)
        raw_frames.append(frame)
    write_video(raw_frames, vid_path, fps=fps)  # RGB in
    print_status('Ego frames saved', str(ego_dir))
    print_status('Ego raw video', vid_path)
    return vid_path


def render_ego(points: np.ndarray, colors: np.ndarray, extrinsics: np.ndarray,
               intrinsics: np.ndarray, image_hw: tuple, output_dir: str = 'out',
               backend: str = 'auto', save: bool = True) -> EgoRender:
    """Rasterize the scene from each ego pose. extrinsics [T,4,4] w2c."""
    H, W = image_hw
    K = intrinsics[0] if intrinsics.ndim == 3 else intrinsics

    # gsplat needs CUDA: use it locally if available, else offload to a RunPod box
    # over HTTP, else fall back to the always-works CPU z-buffer splatter.
    from src.remote import remote_available, remote_render
    if backend == 'auto':
        if _gsplat_available():
            backend = 'gsplat'
        elif remote_available('gsplat'):
            backend = 'remote-gsplat'
        else:
            backend = 'cpu'
    elif backend == 'gsplat' and not _gsplat_available():
        if remote_available('gsplat'):
            backend = 'remote-gsplat'
        else:
            from src.remote import explain_unavailable
            raise RuntimeError(
                "gsplat render needs a CUDA GPU and none is reachable: "
                + explain_unavailable('gsplat')
                + "  (Or pass --render-backend cpu to render locally.)")
    status_banner('RENDER EGO', f'backend={backend}, {len(extrinsics)} frames @ {W}x{H}')

    if backend == 'gsplat':
        render = _render_gsplat(points, colors, extrinsics, K, H, W)
    elif backend == 'remote-gsplat':
        render = remote_render(points, colors, extrinsics, K, image_hw)
    elif backend == 'cpu':
        render = _render_cpu(points, colors, extrinsics, K, H, W)
    else:
        raise ValueError(f"Unknown render backend: {backend}")

    hole_frac = float((render.masks > 0).mean())
    print_status('Backend used', render.backend)
    print_status('Mean hole fraction', f'{hole_frac*100:.1f}%')
    if hole_frac > 0.6:
        logger.warning("Holes cover >60% of the ego view — point cloud is too sparse "
                       "or the ego camera looks away from the reconstructed region.")
    if save:
        save_ego_render(render, output_dir)
    return render
