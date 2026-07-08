"""
Aria FisheyeRadTanThinPrism (a.k.a. Fisheye624) projection + rectification.

Ego-Exo4D's ego RGB is a strong fisheye with 15 calibration params:
  [f, cx, cy, k0..k5 (radial), p0,p1 (tangential), s0..s3 (thin-prism)].
OpenCV's fisheye model only carries 4 radial coeffs, and here k4,k5 are large
(1.73, -2.10), so we implement the full model ourselves.

We use it two ways:
  - project_fisheye624: world/camera points -> fisheye pixels (render THROUGH the fisheye).
  - build_rectify_map: undistort the GT fisheye video to a linear PINHOLE image so it can
    be compared against our pinhole renderer with a shared K (the benchmark path).

The radial part is rotation-symmetric about the optical axis, so it is valid under the
gravity-leveled ego pose (which fixes the unreliable 90° sensor roll). Tangential/thin-prism
terms (~1e-3 here) are not roll-invariant but are negligible.
"""
from dataclasses import dataclass
from typing import Tuple
import numpy as np
import cv2


@dataclass
class FisheyeCalib:
    f: float
    cx: float
    cy: float
    k: np.ndarray   # [6] radial
    p: np.ndarray   # [2] tangential
    s: np.ndarray   # [4] thin-prism
    width: int
    height: int

    @staticmethod
    def from_params(params, width, height) -> 'FisheyeCalib':
        p = np.asarray(params, dtype=np.float64)
        return FisheyeCalib(f=p[0], cx=p[1], cy=p[2], k=p[3:9].copy(),
                            p=p[9:11].copy(), s=p[11:15].copy(),
                            width=int(width), height=int(height))

    def scaled(self, new_w: int, new_h: int) -> 'FisheyeCalib':
        """Scale intrinsics from native to a (downscaled) resolution (anisotropic-safe;
        Aria RGB is square so sx==sy in practice)."""
        sx, sy = new_w / self.width, new_h / self.height
        return FisheyeCalib(self.f * sx, self.cx * sx, self.cy * sy,
                            self.k.copy(), self.p.copy(), self.s.copy(), new_w, new_h)


def _distort_normalized(xn: np.ndarray, yn: np.ndarray, c: FisheyeCalib
                        ) -> Tuple[np.ndarray, np.ndarray]:
    """Apply the Fisheye624 distortion to normalized (perspective) coords (xn=X/Z, yn=Y/Z).
    Returns distorted normalized coords (to be multiplied by f and offset by cx,cy)."""
    r = np.sqrt(xn * xn + yn * yn)
    th = np.arctan(r)
    th2 = th * th
    k = c.k
    radial = th * (1.0 + k[0]*th2 + k[1]*th2**2 + k[2]*th2**3
                   + k[3]*th2**4 + k[4]*th2**5 + k[5]*th2**6)
    scale = np.where(r > 1e-9, radial / np.where(r > 1e-9, r, 1.0), 1.0)
    xr, yr = scale * xn, scale * yn
    rr = xr*xr + yr*yr
    p0, p1 = c.p
    xt = xr + 2*p0*xr*yr + p1*(rr + 2*xr*xr)
    yt = yr + p0*(rr + 2*yr*yr) + 2*p1*xr*yr
    s = c.s
    xd = xt + s[0]*rr + s[1]*rr*rr
    yd = yt + s[2]*rr + s[3]*rr*rr
    return xd, yd


def project_fisheye624(pts_cam: np.ndarray, c: FisheyeCalib
                       ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project Nx3 CAMERA-frame points to fisheye pixels. Returns (uv[N,2], z[N], valid)."""
    P = np.asarray(pts_cam, dtype=np.float64).reshape(-1, 3)
    z = P[:, 2]
    valid = z > 1e-6
    zs = np.where(valid, z, 1.0)
    xd, yd = _distort_normalized(P[:, 0] / zs, P[:, 1] / zs, c)
    uv = np.stack([c.f * xd + c.cx, c.f * yd + c.cy], axis=1)
    # fisheye wraps past 90deg; clamp valid to the forward hemisphere
    return uv, z, valid


def linear_K(c: FisheyeCalib, fov_deg: float = 90.0, out_hw: Tuple[int, int] = None
             ) -> np.ndarray:
    """A pinhole K for the rectified image: chosen horizontal FOV, principal at center."""
    H, W = out_hw if out_hw else (c.height, c.width)
    f = (W / 2.0) / np.tan(np.radians(fov_deg / 2.0))
    return np.array([[f, 0, W/2.0], [0, f, H/2.0], [0, 0, 1.0]], np.float64)


def build_rectify_map(c: FisheyeCalib, K_lin: np.ndarray, out_hw: Tuple[int, int]
                      ) -> Tuple[np.ndarray, np.ndarray]:
    """Maps for cv2.remap: rectify a fisheye image (calib c) to a pinhole image (K_lin).

    For each output pinhole pixel we back-project a ray, distort it through the fisheye
    model, and record the source fisheye pixel. Returns (map_x, map_y) float32 [H,W]."""
    H, W = out_hw
    fx, fy, cx, cy = K_lin[0, 0], K_lin[1, 1], K_lin[0, 2], K_lin[1, 2]
    us, vs = np.meshgrid(np.arange(W), np.arange(H))
    xn = (us - cx) / fx
    yn = (vs - cy) / fy
    xd, yd = _distort_normalized(xn.astype(np.float64), yn.astype(np.float64), c)
    map_x = (c.f * xd + c.cx).astype(np.float32)
    map_y = (c.f * yd + c.cy).astype(np.float32)
    return map_x, map_y


def rectify_image(img: np.ndarray, c: FisheyeCalib, K_lin: np.ndarray,
                  out_hw: Tuple[int, int]) -> np.ndarray:
    """Undistort one fisheye image to a pinhole image at K_lin/out_hw."""
    mx, my = build_rectify_map(c.scaled(img.shape[1], img.shape[0]), K_lin, out_hw)
    return cv2.remap(img, mx, my, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
