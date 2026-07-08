"""
Observability gate — the runtime counterpart of proofs/Exo2Ego/Identifiability.lean.

The proof says a faithful ego view is recoverable IFF the exo observation determines it,
and pins the minimum measurements a clip must supply. This module measures those signals
on actual frames and reports WHICH theorem fires:

  - face never visible            -> `backshots_dont_work`        (gaze unobservable)
  - no parallax (static camera)   -> `missing_measurement_kills_it` (depth unobservable)
  - no scale cue                  -> `missing_measurement_kills_it` (scale unobservable)
  - all present                   -> `recovery_possible_of_determined` (green)

These are HEURISTIC proxies for the formal hypotheses (a Haar face detector for "face
ever imaged", optical-flow displacement for parallax baseline B/Z, a HOG person detector
for a metric scale cue) — enough to refuse a backshot up front instead of silently
rendering a pan, with the expected image-space error from the boxed formulas:
    orientation error  ->  ~ f·Δθ px   (uniform, no depth attenuation)
    position error     ->  ~ f·Δp/Z px (parallax, near content worst)
    depth error        ->  σ_Z/Z ≈ (Z/(f·B))·σ_px
"""
from dataclasses import dataclass, field
from typing import List, Optional
import os

import numpy as np
import cv2

from src.utils import status_banner, print_status, logger


@dataclass
class Observability:
    parallax_px: float          # median feature displacement across spread frames
    parallax_ok: bool           # enough baseline B/Z to triangulate depth
    face_frac: float            # fraction of frames with a detectable face
    face_visible: bool          # face ever imaged -> gaze observable
    scale_cue: bool             # a person/known-size object -> metric scale
    verdict: str                # 'recoverable' | 'impossible' | 'degraded'
    theorem: str                # which Lean theorem the clip triggers
    reasons: List[str] = field(default_factory=list)
    expected_slop_px: Optional[float] = None   # predicted ego image error (px)


# thresholds (proxies; documented, not magic)
_PARALLAX_STATIC = 2.0    # below this px ~ static camera -> no triangulation
_PARALLAX_GOOD = 12.0     # above this ~ solid baseline
_FACE_MIN_FRAMES = 1      # face in >=1 frame satisfies "ever observed"


def _median_parallax(frames: List[np.ndarray], max_pairs: int = 6) -> float:
    """Median optical-flow displacement (px) between spread-out frame pairs.

    Proxy for baseline/depth: for a translating camera, image motion ≈ f·(B/Z), so this
    px number is f·(B/Z) up to rotation/scene-motion. Mirrors reconstruct.estimate_parallax.
    """
    if len(frames) < 2:
        return 0.0
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    idxs = np.linspace(0, len(frames) - 1, min(max_pairs + 1, len(frames))).astype(int)
    disps = []
    for a, b in zip(idxs[:-1], idxs[1:]):
        p0 = cv2.goodFeaturesToTrack(gray[a], maxCorners=200, qualityLevel=0.01, minDistance=7)
        if p0 is None:
            continue
        p1, st, _ = cv2.calcOpticalFlowPyrLK(gray[a], gray[b], p0, None)
        if p1 is None or st is None:
            continue
        good = st.flatten() == 1
        if good.sum() == 0:
            continue
        d = np.linalg.norm((p1[good] - p0[good]).reshape(-1, 2), axis=1)
        disps.append(float(np.median(d)))
    return float(np.median(disps)) if disps else 0.0


def _face_fraction(frames: List[np.ndarray]) -> float:
    """Fraction of frames with a detectable face (frontal OR profile + mirror)."""
    fdir = cv2.data.haarcascades
    frontal = cv2.CascadeClassifier(os.path.join(fdir, 'haarcascade_frontalface_default.xml'))
    profile = cv2.CascadeClassifier(os.path.join(fdir, 'haarcascade_profileface.xml'))
    hits = 0
    for f in frames:
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        found = (len(frontal.detectMultiScale(gray, 1.1, 5)) > 0
                 or len(profile.detectMultiScale(gray, 1.1, 5)) > 0
                 or len(profile.detectMultiScale(cv2.flip(gray, 1), 1.1, 5)) > 0)
        hits += int(found)
    return hits / max(1, len(frames))


def _person_present(frames: List[np.ndarray]) -> bool:
    """A standing person is a metric scale cue (~1.7 m). HOG people detector on a subset."""
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    for f in frames[:: max(1, len(frames) // 4)]:
        img = f if max(f.shape[:2]) <= 640 else cv2.resize(f, (0, 0), fx=640 / max(f.shape[:2]), fy=640 / max(f.shape[:2]))
        rects, _ = hog.detectMultiScale(img, winStride=(8, 8))
        if len(rects) > 0:
            return True
    return False


def assess(frames: List[np.ndarray], K: Optional[np.ndarray] = None,
           report: bool = True) -> Observability:
    """Evaluate the proof's hypotheses on real frames; classify the clip."""
    px = _median_parallax(frames)
    parallax_ok = px >= _PARALLAX_GOOD
    face_frac = _face_fraction(frames)
    face_visible = face_frac * len(frames) >= _FACE_MIN_FRAMES and face_frac > 0
    # a visible face is itself a known-size scale cue (~face height / interpupillary),
    # so face ⇒ scale; otherwise fall back to a standing-person (HOG) detection.
    scale_cue = face_visible or _person_present(frames)

    f = float(K[0, 0]) if K is not None else (0.9 * max(frames[0].shape[:2]) if frames else 500.0)

    reasons, theorem, verdict = [], 'recovery_possible_of_determined', 'recoverable'
    slop = None

    # gaze (orientation) — dominant, no depth attenuation. Missing => impossible.
    if not face_visible:
        verdict, theorem = 'impossible', 'backshots_dont_work'
        reasons.append("FACE never imaged -> gaze (3 DoF) unobservable. Backshot. "
                       f"Expected ego error ~ f·Δθ with Δθ up to ~90deg (≈{f:.0f}px+ shift).")
        slop = f * np.radians(45)
    # parallax (depth+scale). Static camera => impossible to triangulate.
    if px < _PARALLAX_STATIC:
        verdict, theorem = 'impossible', 'missing_measurement_kills_it'
        reasons.append(f"NO PARALLAX (median flow {px:.1f}px < {_PARALLAX_STATIC}) -> "
                       "depth unobservable (σ_Z/Z→∞). Static-camera / single view.")
    elif not parallax_ok and verdict != 'impossible':
        verdict = 'degraded'
        reasons.append(f"WEAK parallax ({px:.1f}px < {_PARALLAX_GOOD}) -> thin baseline, "
                       "noisy depth; reconstruction will be shaky.")
    # scale cue (only matters because we inject the metric eye-offset prior)
    if not scale_cue:
        if verdict == 'recoverable':
            verdict = 'degraded'
        reasons.append("NO SCALE CUE (no person/known object detected) -> metric eye-offset "
                       "mis-applied (eye height/forward in wrong units).")

    if verdict == 'recoverable' and not reasons:
        reasons.append("parallax + face + scale all present -> ego frame is determined "
                       "(recovery_possible_of_determined).")

    obsv = Observability(px, parallax_ok, face_frac, face_visible, scale_cue,
                         verdict, theorem, reasons, slop)
    if report:
        _print(obsv)
    return obsv


def _print(o: Observability):
    icon = {'recoverable': '🟢', 'degraded': '🟡', 'impossible': '🔴'}[o.verdict]
    status_banner('OBSERVABILITY', f'{icon} {o.verdict.upper()}  (Lean: {o.theorem})')
    print_status('Parallax (median flow px)', f'{o.parallax_px:.1f}  '
                 f'[{"ok" if o.parallax_ok else "weak/none"}]')
    print_status('Face ever visible', f'{o.face_visible}  ({o.face_frac*100:.0f}% of frames)')
    print_status('Scale cue (person/object)', str(o.scale_cue))
    for r in o.reasons:
        print_status('•', r)
    if o.verdict == 'impossible':
        logger.warning(f"This clip cannot yield a faithful ego view — see Lean theorem "
                       f"`{o.theorem}`. The render will be a plausible guess, not the truth.")


if __name__ == '__main__':
    import argparse
    from src.utils import sample_frames
    ap = argparse.ArgumentParser(description="Observability gate for an exo clip")
    ap.add_argument('input')
    ap.add_argument('--frames', type=int, default=16)
    ap.add_argument('--stride', type=int, default=4)
    args = ap.parse_args()
    frames = sample_frames(args.input, stride=args.stride, max_frames=args.frames)
    assess(frames)
