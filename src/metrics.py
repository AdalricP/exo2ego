"""
Image / video quality metrics for the exo->ego benchmark.

These are the SAME metrics the Ego-Exo4D "Relations -> Translation -> Ego clip
generation" benchmark reports (docs.ego-exo4d-data.org/benchmarks/relations/translation):

  - PSNR  : pixel fidelity (higher better)
  - SSIM  : structural similarity, luminance/contrast/structure (higher better, [-1,1])
  - LPIPS : learned perceptual distance (AlexNet features; lower better)
  optional:
  - DISTS / CLIP-sim : perceptual metrics from the same benchmark table — wired only
    if the optional deps are installed (skipped with a note otherwise).

All functions take RGB uint8 frames (HxWx3) or lists thereof. A boolean `mask`
(HxW, True=evaluate) restricts the metric to a region — used for the strict
masked-region variant; full-frame (mask=None) is our default protocol.

NOTE ON FAIRNESS: PSNR/SSIM compare against ground-truth pixels, so predicted and GT
frames must be (a) the same temporal sampling and (b) the same resolution. The harness
in benchmark.py resamples GT to the predicted frame count and resizes to match before
calling these. LPIPS loads its weights lazily (downloaded once, CPU is fine).
"""
from dataclasses import dataclass, asdict
from typing import List, Optional, Dict
import numpy as np
import cv2

from src.utils import logger

# --- lazy singletons (heavy imports / model weights loaded on first use) ---
_LPIPS_NET = None


def _to_uint8_rgb(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def _match_size(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Resize pred to gt's (H,W) if they differ (area interp for down, cubic for up)."""
    if pred.shape[:2] == gt.shape[:2]:
        return pred
    H, W = gt.shape[:2]
    interp = cv2.INTER_AREA if pred.shape[0] > H else cv2.INTER_CUBIC
    return cv2.resize(pred, (W, H), interpolation=interp)


def psnr(pred: np.ndarray, gt: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Peak signal-to-noise ratio (dB). Inf-safe (identical images -> capped at 100)."""
    pred = _match_size(_to_uint8_rgb(pred), _to_uint8_rgb(gt)).astype(np.float64)
    gt = _to_uint8_rgb(gt).astype(np.float64)
    if mask is not None:
        sel = mask.astype(bool)
        if sel.sum() == 0:
            return float('nan')
        diff = (pred - gt)[sel]
    else:
        diff = (pred - gt).reshape(-1)
    mse = float(np.mean(diff ** 2))
    if mse <= 1e-9:
        return 100.0
    return float(20.0 * np.log10(255.0) - 10.0 * np.log10(mse))


def ssim(pred: np.ndarray, gt: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Structural similarity (mean over channels). Uses skimage; masked via the SSIM map."""
    from skimage.metrics import structural_similarity as sk_ssim
    pred = _match_size(_to_uint8_rgb(pred), _to_uint8_rgb(gt))
    gt = _to_uint8_rgb(gt)
    val, smap = sk_ssim(gt, pred, channel_axis=2, full=True, data_range=255)
    if mask is None:
        return float(val)
    sel = mask.astype(bool)
    if sel.sum() == 0:
        return float('nan')
    return float(smap[sel].mean())


def _lpips_net():
    global _LPIPS_NET
    if _LPIPS_NET is None:
        import lpips, torch  # noqa
        _LPIPS_NET = lpips.LPIPS(net='alex', verbose=False).eval()
    return _LPIPS_NET


def lpips_score(pred: np.ndarray, gt: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Learned Perceptual Image Patch Similarity (AlexNet, lower=better).

    A mask is applied by zeroing pred and gt identically OUTSIDE the region before the
    forward pass (LPIPS has no native masking; this is the standard approximation)."""
    import torch
    net = _lpips_net()
    pred = _match_size(_to_uint8_rgb(pred), _to_uint8_rgb(gt))
    gt = _to_uint8_rgb(gt)
    if mask is not None:
        sel = mask.astype(bool)[..., None]
        pred = pred * sel
        gt = gt * sel

    def t(x):  # HWC uint8 [0,255] -> NCHW float [-1,1]
        x = torch.from_numpy(x.astype(np.float32) / 127.5 - 1.0)
        return x.permute(2, 0, 1).unsqueeze(0)

    with torch.no_grad():
        d = net(t(pred), t(gt))
    return float(d.item())


@dataclass
class FrameScore:
    psnr: float
    ssim: float
    lpips: float


@dataclass
class SequenceScore:
    n_frames: int
    psnr: float          # mean over frames
    ssim: float
    lpips: float
    psnr_std: float
    ssim_std: float
    lpips_std: float
    per_frame: List[Dict] = None

    def as_dict(self) -> Dict:
        d = asdict(self)
        return d


def score_sequence(pred_frames: List[np.ndarray], gt_frames: List[np.ndarray],
                   masks: Optional[List[np.ndarray]] = None,
                   with_lpips: bool = True) -> SequenceScore:
    """Score two equal-length RGB frame lists. Returns means + per-frame breakdown.

    pred/gt must already be temporally aligned (frame i <-> frame i). Sizes may differ
    (pred is resized to gt per-frame). masks[i] (HxW, True=evaluate) is optional.
    """
    n = min(len(pred_frames), len(gt_frames))
    if n == 0:
        raise ValueError("no frames to score")
    if len(pred_frames) != len(gt_frames):
        logger.warning(f"pred/gt frame count differ ({len(pred_frames)} vs "
                       f"{len(gt_frames)}); scoring first {n}.")
    per = []
    for i in range(n):
        m = masks[i] if masks is not None else None
        row = {'psnr': psnr(pred_frames[i], gt_frames[i], m),
               'ssim': ssim(pred_frames[i], gt_frames[i], m)}
        if with_lpips:
            row['lpips'] = lpips_score(pred_frames[i], gt_frames[i], m)
        per.append(row)

    def col(k):
        v = np.array([r[k] for r in per if k in r and not np.isnan(r[k])], dtype=np.float64)
        return (float(v.mean()), float(v.std())) if len(v) else (float('nan'), 0.0)

    pm, ps = col('psnr')
    sm, ss = col('ssim')
    lm, ls = col('lpips') if with_lpips else (float('nan'), 0.0)
    return SequenceScore(n, pm, sm, lm, ps, ss, ls, per)


def _fit_affine(pred: np.ndarray, gt: np.ndarray, sel: np.ndarray):
    """Per-channel least-squares gain+bias mapping pred->gt over the boolean sel."""
    ab = []
    for c in range(3):
        x = pred[..., c][sel].astype(np.float64)
        y = gt[..., c][sel].astype(np.float64)
        ab.append(np.polyfit(x, y, 1) if x.std() > 1e-6 else (1.0, float(y.mean() - x.mean())))
    return ab


def _apply_affine(pred: np.ndarray, ab) -> np.ndarray:
    out = np.empty_like(pred, dtype=np.float32)
    for c in range(3):
        a, b = ab[c]
        out[..., c] = np.clip(a * pred[..., c] + b, 0, 255)
    return out.astype(np.uint8)


def photometric_align(pred_frames: List[np.ndarray], gt_frames: List[np.ndarray],
                      masks: Optional[List[np.ndarray]] = None,
                      mode: str = 'global') -> List[np.ndarray]:
    """Correct a global exposure / white-balance mismatch between pred and GT before
    scoring — the render inherits the exo camera's ISP tone, which differs from the GT
    ego sensor (Aria). Standard practice for cross-camera / real-world NVS evaluation
    (per-image affine in NeRF-W, Mip-NeRF 360). This does NOT move geometry or structure;
    it fits a per-channel gain+bias on the valid region.

      mode='global'   : ONE affine fit across the whole clip (a single fixed correction;
                        the conservative, most defensible variant — no per-frame peeking).
      mode='per-frame': a per-frame affine (adapts to auto-exposure; optimistic upper bound).
    """
    if mode in (None, 'none'):
        return pred_frames
    n = min(len(pred_frames), len(gt_frames))
    pred = [_match_size(_to_uint8_rgb(pred_frames[i]), _to_uint8_rgb(gt_frames[i])) for i in range(n)]
    gt = [_to_uint8_rgb(gt_frames[i]) for i in range(n)]
    sel = [(masks[i].astype(bool) if masks is not None else np.ones(gt[i].shape[:2], bool))
           for i in range(n)]
    if mode == 'global':
        ab = []
        for c in range(3):
            xs = np.concatenate([pred[i][..., c][sel[i]].astype(np.float64) for i in range(n)])
            ys = np.concatenate([gt[i][..., c][sel[i]].astype(np.float64) for i in range(n)])
            ab.append(np.polyfit(xs, ys, 1) if xs.std() > 1e-6 else (1.0, float(ys.mean() - xs.mean())))
        return [_apply_affine(pred[i], ab) for i in range(n)]
    if mode == 'per-frame':
        return [_apply_affine(pred[i], _fit_affine(pred[i], gt[i], sel[i])) for i in range(n)]
    raise ValueError(f"unknown photometric-align mode {mode!r}")


def read_video_rgb(path: str) -> List[np.ndarray]:
    """Read a whole video as a list of RGB uint8 frames."""
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return out


def resample_to(frames: List[np.ndarray], n: int) -> List[np.ndarray]:
    """Pick n frames evenly spanning the clip (temporal alignment to a target count)."""
    if not frames:
        return []
    idx = np.linspace(0, len(frames) - 1, n).astype(int)
    return [frames[i] for i in idx]
