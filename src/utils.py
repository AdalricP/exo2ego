import os
import json
import logging
from pathlib import Path
from typing import Tuple, Optional
import numpy as np
import cv2

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_dotenv(path: Optional[str] = None) -> None:
    """Load KEY=VALUE lines from a repo-root .env into os.environ (without overriding
    vars already set). Lets `runpod_api_key=...` in .env reach the app — Claude Code
    and other launchers start a fresh shell that won't inherit an interactive export.
    Tolerates `export `, quotes, blank lines and # comments. Best-effort, never raises.
    """
    if path is None:
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env')
    if not os.path.isfile(path):
        return
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#') or '=' not in line:
                    continue
                k, _, v = line.partition('=')
                k = k.strip()
                if k.startswith('export '):
                    k = k[len('export '):].strip()
                v = v.strip().strip('"').strip("'")
                if k:
                    os.environ.setdefault(k, v)
    except Exception as e:
        logger.warning(f".env load skipped: {e}")


# auto-load on import so every entry point (run.py, app.py, python -m src.runpod_api)
# picks up secrets/config from .env
load_dotenv()

def ensure_dir(path: str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

def status_banner(stage: str, message: str = ""):
    line = f"{'='*70}"
    print(f"\n{line}")
    print(f"  {stage.upper()}")
    if message:
        print(f"  {message}")
    print(f"{line}\n")

def print_status(key: str, value: str):
    print(f"  {key:<30} {value}")

def get_video_info(video_path: str) -> dict:
    """Extract video metadata (fps, frame count, resolution)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    return {
        'fps': fps,
        'frame_count': frame_count,
        'width': width,
        'height': height,
    }

def sample_frames(video_path: str, stride: int = 4, max_frames: Optional[int] = None) -> list:
    """Sample frames from video at given stride."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    frame_idx = 0
    sampled_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % stride == 0:
            frames.append(frame)
            sampled_idx += 1
            if max_frames and sampled_idx >= max_frames:
                break

        frame_idx += 1

    cap.release()
    return frames

def save_frames(frames: list, output_dir: str):
    """Save sampled frames to disk."""
    ensure_dir(output_dir)
    for i, frame in enumerate(frames):
        cv2.imwrite(os.path.join(output_dir, f'frame_{i:06d}.png'), frame)

def load_intrinsics(calib_path: str) -> np.ndarray:
    """Load camera intrinsics K (3x3) from calibration file (JSON or numpy)."""
    if calib_path.endswith('.json'):
        with open(calib_path) as f:
            data = json.load(f)
            return np.array(data['K']).reshape(3, 3)
    elif calib_path.endswith('.npy'):
        return np.load(calib_path)
    else:
        raise ValueError(f"Unsupported calibration format: {calib_path}")

def save_point_cloud_ply(points: np.ndarray, colors: Optional[np.ndarray] = None,
                         output_path: str = 'point_cloud.ply'):
    """Save point cloud to binary little-endian PLY.

    Vectorized (no per-point Python loop) so it stays fast for the millions of
    points a monocular unprojection produces.
    """
    parent = os.path.dirname(output_path)
    if parent:
        ensure_dir(parent)

    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    n = len(points)

    if colors is None:
        colors = np.full((n, 3), 100, dtype=np.uint8)
    else:
        colors = np.clip(np.asarray(colors), 0, 255).astype(np.uint8).reshape(-1, 3)

    # Structured array matching the PLY element layout (xyz float32 + rgb uint8).
    vertex = np.empty(n, dtype=[
        ('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
        ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
    ])
    vertex['x'], vertex['y'], vertex['z'] = points[:, 0], points[:, 1], points[:, 2]
    vertex['red'], vertex['green'], vertex['blue'] = colors[:, 0], colors[:, 1], colors[:, 2]

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )

    with open(output_path, 'wb') as f:
        f.write(header.encode('ascii'))
        f.write(vertex.tobytes())

    logger.info(f"Saved point cloud: {output_path} ({n} points)")

def write_video(frames, path: str, fps: float = 12.0, is_bgr: bool = False):
    """Write H.264 (yuv420p) video via imageio-ffmpeg — plays in QuickTime, Safari,
    and the Gradio web player. OpenCV's mp4v/FMP4 output shows as GREEN BLOCKS in those
    players, so all pipeline videos go through here instead of cv2.VideoWriter.

    frames: iterable of HxWx3 uint8. Pass is_bgr=True for OpenCV-order (BGR) frames.
    """
    import imageio
    parent = os.path.dirname(path)
    if parent:
        ensure_dir(parent)
    out = []
    for f in frames:
        f = np.asarray(f)
        if is_bgr:
            f = f[..., ::-1]
        out.append(np.ascontiguousarray(np.clip(f, 0, 255).astype(np.uint8)))
    # macro_block_size=16 keeps H.264 happy; 336/480/640 are already multiples of 16.
    imageio.mimwrite(path, out, fps=fps, codec='libx264',
                     macro_block_size=16, pixelformat='yuv420p')
    logger.info(f"Wrote video: {path} ({len(out)} frames, H.264)")


def estimate_camera_intrinsics(height: int, width: int, fov: float = 50.0) -> np.ndarray:
    """Estimate camera intrinsics K from video resolution and assumed FOV."""
    focal_length = (width / 2.0) / np.tan(np.radians(fov / 2.0))
    cx = width / 2.0
    cy = height / 2.0
    K = np.array([
        [focal_length, 0, cx],
        [0, focal_length, cy],
        [0, 0, 1]
    ])
    return K
