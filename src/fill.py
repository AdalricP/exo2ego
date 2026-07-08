"""
Fill stage: THE generative model integration.

Runs SDXL-inpainting on each rendered ego frame, masked to holes, then HARD
COMPOSITES in pixel space so geometry-true pixels are never altered:

    final = render*(1-m) + generated*m      (m = feathered hole mask in [0,1])

The model is pretrained only (no fine-tuning). It runs in 2D on rendered ego frames
(NOT in 3D space) — that boundary is intentional and documented in PLAN.md.

Toggle with `enabled`; the whole pipeline must work with fill OFF (returns the raw
render unchanged). FLUX.1 Fill can drop in later behind the same `fill_frames` API.

API verified in CLAUDE.md (diffusers AutoPipelineForInpainting).
"""
import os
from typing import List, Optional

import numpy as np
import cv2

from src.utils import status_banner, print_status, ensure_dir, logger, write_video

DEFAULT_PROMPT = ("photorealistic first-person point-of-view, natural continuation of "
                  "the scene, consistent lighting and texture, high detail")
NEGATIVE_PROMPT = "blurry, distorted, watermark, text, artifacts, seams"


class _NullCtx:
    def __enter__(self): return None
    def __exit__(self, *a): return False


_PIPE_CACHE = {}


def _load_pipe(model: str, device: str):
    """Load (and process-cache) the SDXL-inpaint pipeline. Caching matters on the remote
    server: without it every /fill request reloads ~7GB into VRAM and blows the proxy's
    ~100s timeout. Keyed by (model, device)."""
    key = (model, device)
    if key in _PIPE_CACHE:
        return _PIPE_CACHE[key]
    import torch
    from diffusers import AutoPipelineForInpainting
    dtype = torch.float16 if device == 'cuda' else torch.float32
    kwargs = dict(torch_dtype=dtype)
    if device == 'cuda':
        kwargs['variant'] = 'fp16'
    logger.info(f"Loading inpaint pipeline: {model} ({device}, {dtype})")
    pipe = AutoPipelineForInpainting.from_pretrained(model, **kwargs).to(device)
    pipe.set_progress_bar_config(disable=True)
    _PIPE_CACHE[key] = pipe
    return pipe


def _feather(mask: np.ndarray, feather_px: int = 5) -> np.ndarray:
    """Hole mask (uint8 255=hole) -> soft alpha [0,1], feathered INWARD only.

    Uses a distance transform so alpha is exactly 0 on every known pixel and ramps
    up to 1 as you move `feather_px` into the hole. This guarantees the hard-composite
    invariant: known (geometry-true) pixels are NEVER altered, while the generated
    content still fades in across the seam instead of showing a hard edge.
    """
    binary = (mask > 0).astype(np.uint8)
    if feather_px <= 0:
        return binary.astype(np.float32)
    # distance (px) from each hole pixel to the nearest known pixel
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
    return np.clip(dist / float(feather_px), 0.0, 1.0).astype(np.float32)


def hard_composite(render_rgb: np.ndarray, gen_rgb: np.ndarray,
                   mask: np.ndarray, feather_px: int = 5) -> np.ndarray:
    """final = render*(1-m) + gen*m, with a feathered seam. Known pixels preserved."""
    m = _feather(mask, feather_px)[..., None]
    out = render_rgb.astype(np.float32) * (1 - m) + gen_rgb.astype(np.float32) * m
    return np.clip(out, 0, 255).astype(np.uint8)


def _inpaint_one(pipe, rgb: np.ndarray, mask: np.ndarray, prompt: str,
                 steps: int, guidance: float, work_res: int = 1024) -> np.ndarray:
    """Run SDXL-inpaint on a single frame; returns generated RGB at original size."""
    from PIL import Image
    H, W = rgb.shape[:2]
    rgb_r = cv2.resize(rgb, (work_res, work_res), interpolation=cv2.INTER_LINEAR)
    mask_r = cv2.resize(mask, (work_res, work_res), interpolation=cv2.INTER_NEAREST)

    pil_img = Image.fromarray(rgb_r)
    pil_mask = Image.fromarray(mask_r)  # white=inpaint, matches our 255=hole
    gen = pipe(prompt=prompt, negative_prompt=NEGATIVE_PROMPT,
               image=pil_img, mask_image=pil_mask,
               num_inference_steps=steps, strength=0.99,
               guidance_scale=guidance, width=work_res, height=work_res).images[0]
    gen_np = np.asarray(gen)[..., :3]
    return cv2.resize(gen_np, (W, H), interpolation=cv2.INTER_LINEAR)


def fill_frames(rgb_frames: np.ndarray, masks: np.ndarray, enabled: bool = True,
                model: str = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
                prompt: str = DEFAULT_PROMPT, steps: int = 25, guidance: float = 7.5,
                device: Optional[str] = None, output_dir: str = 'out',
                fps: float = 12.0, save: bool = True) -> np.ndarray:
    """Inpaint holes across all ego frames + hard-composite. Returns [T,H,W,3] uint8.

    With enabled=False, returns rgb_frames unchanged (pipeline still works).
    """
    T = len(rgb_frames)
    status_banner('FILL', f'enabled={enabled}, frames={T}'
                  + (f', model={model}' if enabled else ''))

    if not enabled:
        print_status('Fill', 'OFF — returning raw render')
        out = rgb_frames.copy()
        if save:
            _write_video(out, os.path.join(output_dir, 'ego_filled.mp4'), fps)
        return out

    if device is None:
        from src.reconstruct import _auto_device
        device = _auto_device()

    # Diffusion inpaint is CUDA-only in practice (MPS is slow/unstable). If there's no
    # local CUDA but a RunPod box advertises 'fill', offload the whole stage over HTTP —
    # same code runs there — then hard-composite is already applied server-side.
    if device != 'cuda':
        from src.remote import remote_available, remote_fill, explain_unavailable
        if remote_available('fill'):
            print_status('Device', 'remote CUDA (runpod /fill)')
            try:
                out = remote_fill(rgb_frames, masks, prompt=prompt, steps=steps,
                                  guidance=guidance)
                if save:
                    _save_filled(out, output_dir, fps)
                return out
            except Exception as e:
                logger.error(f"remote /fill failed ({e}); falling back to local.")
        elif device == 'mps':
            logger.warning("SDXL-inpaint on MPS is slow/unstable and no RunPod /fill is "
                           f"reachable ({explain_unavailable('fill')}). Proceeding on MPS.")
    print_status('Device', device)

    try:
        pipe = _load_pipe(model, device)
    except Exception as e:
        logger.error(f"Could not load inpaint pipeline ({e}). Falling back to OpenCV "
                     "Telea inpaint so the stage still produces output.")
        return _fill_opencv(rgb_frames, masks, output_dir, fps, save)

    out = np.zeros_like(rgb_frames)
    for t in range(T):
        if (masks[t] > 0).sum() == 0:
            out[t] = rgb_frames[t]
            continue
        gen = _inpaint_one(pipe, rgb_frames[t], masks[t], prompt, steps, guidance)
        out[t] = hard_composite(rgb_frames[t], gen, masks[t])
        print_status(f'  frame {t+1}/{T}', f'{int((masks[t]>0).mean()*100)}% holes filled')

    if save:
        _save_filled(out, output_dir, fps)
    return out


def _fill_opencv(rgb_frames, masks, output_dir, fps, save):
    """No-GPU fallback: classical Telea inpaint. Keeps the stage functional."""
    out = np.zeros_like(rgb_frames)
    for t in range(len(rgb_frames)):
        bgr = cv2.cvtColor(rgb_frames[t], cv2.COLOR_RGB2BGR)
        filled = cv2.inpaint(bgr, (masks[t] > 0).astype(np.uint8), 3, cv2.INPAINT_TELEA)
        gen = cv2.cvtColor(filled, cv2.COLOR_BGR2RGB)
        out[t] = hard_composite(rgb_frames[t], gen, masks[t])
    if save:
        _save_filled(out, output_dir, fps)
    return out


def _save_filled(frames, output_dir, fps):
    fdir = ensure_dir(os.path.join(output_dir, 'ego_filled'))
    for t in range(len(frames)):
        cv2.imwrite(os.path.join(str(fdir), f'filled_{t:06d}.png'),
                    cv2.cvtColor(frames[t], cv2.COLOR_RGB2BGR))
    _write_video(frames, os.path.join(output_dir, 'ego_filled.mp4'), fps)


def _write_video(frames, path, fps):
    write_video(frames, path, fps=fps)  # frames are RGB
    print_status('Filled ego video', path)
