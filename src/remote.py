"""
Remote compute client — offload the CUDA-only stages (VGGT reconstruct, gsplat
render) to a RunPod GPU box over HTTP, while the rest of the pipeline (ingest, ego
camera, fill, dashboard) keeps running locally.

Model: connect to an ALREADY-RUNNING pod (you start it; we don't create it). The pod
runs `remote_server.py` (FastAPI) behind the RunPod HTTPS proxy. Point us at it with
the EXO2EGO_REMOTE_URL env var or a `remote.json` in the repo root:

    export EXO2EGO_REMOTE_URL=https://<POD_ID>-8000.proxy.runpod.net
    # or  remote.json -> {"url": "https://...", "token": "optional-shared-secret"}

If the pod is unset or unreachable, everything degrades to the local path (monocular
reconstruct + CPU render) exactly as before — remote is purely additive. The client
has NO heavy deps (urllib + numpy only), so it imports fine on the Mac venv.
"""
import io
import os
import json
import zipfile
import urllib.request

import numpy as np

from src.utils import logger

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_TIMEOUT = 900   # VGGT-1B + gsplat over the proxy can take a while
_HEALTH_TIMEOUT = 5      # health pings must be snappy so they never stall the UI


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------
def remote_config():
    """(url, token) from env or remote.json; (None, None) if not configured."""
    url = os.environ.get('EXO2EGO_REMOTE_URL')
    token = os.environ.get('EXO2EGO_REMOTE_TOKEN')
    if not url:
        cfg = os.path.join(ROOT, 'remote.json')
        if os.path.isfile(cfg):
            try:
                with open(cfg) as f:
                    d = json.load(f)
                url = d.get('url')
                token = token or d.get('token')
            except Exception as e:
                logger.warning(f"remote.json present but unreadable: {e}")
    return (url.rstrip('/') if url else None), token


def remote_configured() -> bool:
    return remote_config()[0] is not None


# -----------------------------------------------------------------------------
# Low-level HTTP (stdlib only)
# -----------------------------------------------------------------------------
def _request(path, data=None, content_type=None, timeout=_DEFAULT_TIMEOUT):
    url, token = remote_config()
    if not url:
        raise RuntimeError("No remote configured (set EXO2EGO_REMOTE_URL or remote.json).")
    # The RunPod *.proxy.runpod.net edge is behind Cloudflare, which 403s the default
    # "Python-urllib/x" User-Agent. A normal UA passes (curl works, urllib didn't).
    headers = {'User-Agent': 'exo2ego/1.0 (+https://runpod.io)'}
    if token:
        headers['Authorization'] = f'Bearer {token}'
    if content_type:
        headers['Content-Type'] = content_type
    req = urllib.request.Request(url + path, data=data, headers=headers,
                                 method='POST' if data is not None else 'GET')
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


# -----------------------------------------------------------------------------
# numpy <-> bytes (shared by client and remote_server.py)
# -----------------------------------------------------------------------------
def npz_bytes(**arrays) -> bytes:
    """Serialize named arrays to an in-memory .npz (uncompressed: faster, sizes modest)."""
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def load_npz(raw: bytes):
    return np.load(io.BytesIO(raw), allow_pickle=True)


# -----------------------------------------------------------------------------
# Health / capability probe
# -----------------------------------------------------------------------------
def remote_health(timeout=_HEALTH_TIMEOUT):
    """GET /health -> dict {cuda, gpu, vggt, gsplat} or None if unreachable/unset."""
    url, _ = remote_config()
    if not url:
        return None
    try:
        return json.loads(_request('/health', timeout=timeout))
    except Exception as e:
        logger.warning(f"RunPod compute server not reachable at {url}: {e}")
        return None


def remote_available(capability=None, timeout=_HEALTH_TIMEOUT) -> bool:
    """True iff the pod is up and (optionally) advertises `capability` ('vggt'|'gsplat'|'fill')."""
    h = remote_health(timeout=timeout)
    if not h:
        return False
    if not h.get('cuda', False):
        logger.warning(f"RunPod server up but reports no CUDA: {h}")
        return False
    if capability and not h.get(capability, False):
        logger.warning(f"RunPod server up but '{capability}' unavailable: {h}")
        return False
    return True


def explain_unavailable(capability=None) -> str:
    """Pinpoint WHY the remote GPU isn't usable — for actionable error messages."""
    url, _ = remote_config()
    try:
        from src.runpod_api import api_key
        has_key = bool(api_key())
    except Exception:
        has_key = False

    if not url:
        if has_key:
            return ("a RunPod API key is set but no pod URL was resolved — auto-start "
                    "didn't find/resume a pod. Run `python -m src.runpod_api` to list "
                    "your pods, and set RUNPOD_POD_ID if you have more than one.")
        return ("no RunPod is configured — neither EXO2EGO_REMOTE_URL nor RUNPOD_API_KEY "
                "is set in THIS process. Export one and launch from the same terminal "
                "(verify with `python -m src.runpod_api`).")

    h = remote_health()
    if h is None:
        return (f"the pod URL is set ({url}) but its /health endpoint didn't respond. "
                "The compute server (remote_server.py) is almost certainly not running "
                "on the pod — set the pod's start command to `runpod_serve.sh` (or run "
                "it over SSH), confirm the pod is RUNNING, and that port 8000 is exposed. "
                f"Test it directly: open {url}/health in a browser.")
    if not h.get('cuda'):
        return f"the pod at {url} responded but reports NO CUDA ({h}). Is it a GPU pod?"
    if capability and not h.get(capability):
        return (f"the pod at {url} is up but '{capability}' isn't installed ({h}). "
                "Run runpod_bootstrap.sh on the pod.")
    return f"the pod at {url} reports available ({h})."


# -----------------------------------------------------------------------------
# Offloaded stages
# -----------------------------------------------------------------------------
def remote_reconstruct(frame_paths, method='vggt', timeout=_DEFAULT_TIMEOUT):
    """Ship frame PNGs to the pod, run VGGT there, return a ReconResult."""
    from src.reconstruct import ReconResult
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as zf:
        for i, p in enumerate(frame_paths):
            zf.write(p, arcname=f'frame_{i:06d}.png')
        zf.writestr('meta.json', json.dumps({'method': method}))
    raw = _request('/reconstruct', data=buf.getvalue(),
                   content_type='application/zip', timeout=timeout)
    d = load_npz(raw)
    return ReconResult(
        points=d['points'], colors=d['colors'],
        cam_extrinsics=d['cam_extrinsics'], cam_intrinsics=d['cam_intrinsics'],
        image_hw=tuple(int(x) for x in d['image_hw']), method=str(d['method']))


def remote_render(points, colors, extrinsics, K, image_hw, timeout=_DEFAULT_TIMEOUT):
    """Ship geometry + ego poses to the pod, gsplat-render there, return an EgoRender."""
    from src.render_ego import EgoRender
    body = npz_bytes(
        points=np.asarray(points, np.float32), colors=np.asarray(colors, np.uint8),
        extrinsics=np.asarray(extrinsics, np.float32),
        intrinsics=np.asarray(K, np.float32),
        image_hw=np.asarray(image_hw, np.int32))
    raw = _request('/render', data=body,
                   content_type='application/octet-stream', timeout=timeout)
    d = load_npz(raw)
    return EgoRender(rgb=d['rgb'], depth=d['depth'], alpha=d['alpha'],
                     masks=d['masks'], backend=f"{str(d['backend'])} (runpod)")


def remote_fill(rgb_frames, masks, prompt=None, steps=25, guidance=7.5,
                timeout=_DEFAULT_TIMEOUT):
    """Ship rendered ego frames + hole masks to the pod, SDXL-inpaint there, return
    the hard-composited filled RGB [T,H,W,3] uint8. Diffusion fill is CUDA-only, so
    this is how a Mac/CPU client gets a real generative fill."""
    arrays = dict(rgb=np.asarray(rgb_frames, np.uint8),
                  masks=np.asarray(masks, np.uint8),
                  steps=np.asarray(int(steps), np.int32),
                  guidance=np.asarray(float(guidance), np.float32))
    if prompt is not None:
        arrays['prompt'] = np.array(str(prompt))
    raw = _request('/fill', data=npz_bytes(**arrays),
                   content_type='application/octet-stream', timeout=timeout)
    return load_npz(raw)['rgb']


def remote_refine(rgb_frames, strength=0.4, steps=30, guidance=6.0, prompt=None,
                  timeout=_DEFAULT_TIMEOUT):
    """Ship rendered ego frames to the pod for SDXL img2img refinement (full-frame,
    anchored by `strength`), return refined RGB [T,H,W,3] uint8."""
    arrays = dict(rgb=np.asarray(rgb_frames, np.uint8),
                  strength=np.asarray(float(strength), np.float32),
                  steps=np.asarray(int(steps), np.int32),
                  guidance=np.asarray(float(guidance), np.float32))
    if prompt is not None:
        arrays['prompt'] = np.array(str(prompt))
    raw = _request('/refine', data=npz_bytes(**arrays),
                   content_type='application/octet-stream', timeout=timeout)
    return load_npz(raw)['rgb']
