#!/usr/bin/env python3
"""
exo2ego remote compute server — runs ON the RunPod GPU box. Exposes the two
CUDA-only stages over HTTP so a local (Mac) client can offload just those:

    GET  /health      -> {cuda, gpu, vggt, gsplat, fill}
    POST /reconstruct -> (zip of frame PNGs)      -> reconstruction .npz   (VGGT)
    POST /render      -> (geometry + poses .npz)  -> ego render .npz        (gsplat)
    POST /fill        -> (rendered rgb + masks)   -> filled rgb .npz        (SDXL-inpaint)

It reuses the exact same pipeline code as local (`src.reconstruct._reconstruct_vggt`,
`src.render_ego._render_gsplat`, `src.fill.fill_frames`) — no forked logic.

Start it on the pod (bind 0.0.0.0 so the RunPod proxy can reach it; expose port 8000):
    EXO2EGO_REMOTE_TOKEN=<optional-secret> \
      uvicorn remote_server:app --host 0.0.0.0 --port 8000

Then on the Mac:
    export EXO2EGO_REMOTE_URL=https://<POD_ID>-8000.proxy.runpod.net
    # (and EXO2EGO_REMOTE_TOKEN to match, if you set one)
and run the GUI / run.py normally — VGGT + gsplat now execute here.
"""
import io
import os
import sys
import json
import tempfile
import zipfile

import numpy as np
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import Response

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.remote import npz_bytes, load_npz
from src.utils import logger

app = FastAPI(title="exo2ego-remote")
TOKEN = os.environ.get('EXO2EGO_REMOTE_TOKEN')

# The RunPod proxy (Cloudflare) caps a single request at ~100s. The first SDXL-inpaint
# call would download ~7GB + load into VRAM and blow that. So we warm the pipeline in a
# background thread (off the request path); /warmup reports readiness, and /fill only ever
# runs inference on a small batch once the pipe is cached.
_WARM = {"ready": False, "error": None}
_FILL_MODEL = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"


def _warm_pipe():
    try:
        from src.fill import _load_pipe
        _load_pipe(_FILL_MODEL, 'cuda')
        _WARM["ready"] = True
        logger.info("inpaint pipeline warmed and cached")
    except Exception as e:
        _WARM["error"] = f"{type(e).__name__}: {e}"
        logger.error(f"warmup failed: {e}")


@app.on_event("startup")
def _start_warmup():
    import threading
    try:
        import torch
        if torch.cuda.is_available():
            threading.Thread(target=_warm_pipe, daemon=True).start()
    except Exception:
        pass


@app.get("/warmup")
def warmup():
    return dict(_WARM)


def _check_auth(request: Request):
    if TOKEN and request.headers.get('authorization', '') != f'Bearer {TOKEN}':
        raise HTTPException(status_code=401, detail="bad or missing token")


def _capabilities():
    cuda, gpu, vggt, gsplat = False, None, False, False
    try:
        import torch
        cuda = torch.cuda.is_available()
        if cuda:
            gpu = torch.cuda.get_device_name(0)
    except Exception:
        pass
    try:
        import gsplat  # noqa: F401
        gsplat = True
    except Exception:
        pass
    try:
        from vggt.models.vggt import VGGT  # noqa: F401
        vggt = True
    except Exception:
        pass
    fill = False
    try:
        import diffusers  # noqa: F401
        fill = bool(cuda)   # diffusion inpaint is only worth offloading on CUDA
    except Exception:
        pass
    return {"cuda": bool(cuda), "gpu": gpu, "vggt": vggt, "gsplat": gsplat, "fill": fill}


@app.get("/health")
def health():
    return _capabilities()


@app.post("/reconstruct")
async def reconstruct_endpoint(request: Request):
    _check_auth(request)
    from src.reconstruct import _reconstruct_vggt
    raw = await request.body()
    method = 'vggt'
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            names = zf.namelist()
            if 'meta.json' in names:
                method = json.loads(zf.read('meta.json')).get('method', 'vggt')
            zf.extractall(td)
        paths = sorted(os.path.join(td, f) for f in os.listdir(td) if f.endswith('.png'))
        logger.info(f"/reconstruct: {len(paths)} frames (method={method}) on CUDA")
        res = _reconstruct_vggt(paths, 'cuda')
    return Response(
        npz_bytes(points=res.points, colors=res.colors,
                  cam_extrinsics=res.cam_extrinsics, cam_intrinsics=res.cam_intrinsics,
                  image_hw=np.asarray(res.image_hw, np.int32),
                  method=np.array(res.method)),
        media_type='application/octet-stream')


@app.post("/render")
async def render_endpoint(request: Request):
    _check_auth(request)
    from src.render_ego import _render_gsplat
    d = load_npz(await request.body())
    K = d['intrinsics']
    K = K[0] if K.ndim == 3 else K
    H, W = int(d['image_hw'][0]), int(d['image_hw'][1])
    logger.info(f"/render: {len(d['points']):,} pts, {len(d['extrinsics'])} poses "
                f"@ {W}x{H} on gsplat")
    res = _render_gsplat(d['points'], d['colors'], d['extrinsics'], K, H, W)
    return Response(
        npz_bytes(rgb=res.rgb, depth=res.depth, alpha=res.alpha,
                  masks=res.masks, backend=np.array(res.backend)),
        media_type='application/octet-stream')


@app.post("/fill")
async def fill_endpoint(request: Request):
    """SDXL-inpaint the rendered ego frames on CUDA, hard-composite, return filled RGB.

    Body npz: rgb [T,H,W,3] uint8, masks [T,H,W] uint8 (255=hole), optional scalar
    string 'prompt' and scalar ints 'steps'/floats 'guidance'. Reuses fill.fill_frames
    (same code as local) with device='cuda'; only hole pixels are ever altered."""
    _check_auth(request)
    from src.fill import fill_frames, DEFAULT_PROMPT
    d = load_npz(await request.body())
    rgb = d['rgb']
    masks = d['masks']
    prompt = str(d['prompt']) if 'prompt' in d else DEFAULT_PROMPT
    steps = int(d['steps']) if 'steps' in d else 25
    guidance = float(d['guidance']) if 'guidance' in d else 7.5
    logger.info(f"/fill: {len(rgb)} frames @ {rgb.shape[2]}x{rgb.shape[1]}, "
                f"mean holes {float((masks>0).mean())*100:.1f}%, steps={steps} on CUDA")
    filled = fill_frames(rgb, masks, enabled=True, prompt=prompt, steps=steps,
                         guidance=guidance, device='cuda', save=False)
    return Response(npz_bytes(rgb=filled), media_type='application/octet-stream')


@app.post("/refine")
async def refine_endpoint(request: Request):
    """SDXL img2img refinement: hallucinate plausible crisp detail onto a blurry geometric
    render, anchored to it by a low denoising `strength`. Implemented as a FULL-frame-mask
    inpaint so it reuses the already-cached inpaint pipeline (no second 7GB model). Returns
    refined RGB [T,H,W,3]. Unlike /fill this INTENTIONALLY rewrites the whole frame."""
    _check_auth(request)
    import cv2
    from PIL import Image
    from src.fill import _load_pipe, DEFAULT_PROMPT, NEGATIVE_PROMPT
    d = load_npz(await request.body())
    rgb = d['rgb']
    strength = float(d['strength']) if 'strength' in d else 0.4
    steps = int(d['steps']) if 'steps' in d else 30
    guidance = float(d['guidance']) if 'guidance' in d else 6.0
    prompt = str(d['prompt']) if 'prompt' in d else DEFAULT_PROMPT
    pipe = _load_pipe(_FILL_MODEL, 'cuda')
    T, H, W = rgb.shape[:3]
    R = 1024
    white = Image.fromarray(np.full((R, R), 255, np.uint8))
    logger.info(f"/refine: {T} frames @ {W}x{H}, strength={strength}, steps={steps}")
    out = np.zeros_like(rgb)
    for t in range(T):
        img = Image.fromarray(cv2.resize(rgb[t], (R, R), interpolation=cv2.INTER_LINEAR))
        gen = pipe(prompt=prompt, negative_prompt=NEGATIVE_PROMPT, image=img,
                   mask_image=white, num_inference_steps=steps, strength=strength,
                   guidance_scale=guidance, width=R, height=R).images[0]
        out[t] = cv2.resize(np.asarray(gen)[..., :3], (W, H), interpolation=cv2.INTER_LINEAR)
    return Response(npz_bytes(rgb=out), media_type='application/octet-stream')


if __name__ == '__main__':
    import uvicorn
    port = int(os.environ.get('EXO2EGO_REMOTE_PORT', '8000'))
    print(f"exo2ego remote compute server on :{port}  | caps: {_capabilities()}")
    uvicorn.run(app, host='0.0.0.0', port=port)
