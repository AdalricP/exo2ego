# Architecture

`exo2ego` turns third-person (exo) video into first-person (ego) video by reconstructing
a 3D scene from the exo footage and re-rendering it from a virtual ego camera, then
filling disocclusion holes generatively.

```
exo video
   │
   ▼
ingest ─────────► sample frames, detect topology, OBSERVABILITY GATE
   │                                            (can this clip even work? see PROOF.md)
   ▼
reconstruct ────► 3D scene: point cloud (world frame) + per-frame K, [R|t]
   │              VGGT (multi-view, CUDA) | Depth-Anything-V2 (monocular fallback)
   ▼
ego_camera ─────► virtual ego pose path in the SAME world frame
   │              heuristic (action centroid + offset)  |  --use-gt-ego (real pose)
   ▼
render_ego ─────► rasterize scene from ego pose -> RGB + alpha + depth
   │              gsplat (CUDA) | CPU z-buffer splatter (fallback). hole mask = low alpha
   ▼
fill ───────────► inpaint holes (SDXL) then HARD COMPOSITE: final = render·(1−m) + gen·m
   │
   ▼
ego video  +  rerun dashboard (exo · ego · 3D cloud · frustums · timeline)
```

## Modules (`src/`)

| module | role |
|--------|------|
| `ingest.py` | sample frames, detect single vs multi-view, run the observability gate |
| `observability.py` | runtime counterpart of the Lean proof — refuses/flags un-recoverable clips |
| `reconstruct.py` | VGGT or monocular depth → world-frame point cloud + cameras |
| `ego_camera.py` | author the virtual ego pose path (heuristic or GT) |
| `render_ego.py` | rasterize the scene from ego poses; emit RGB/alpha/depth + hole mask |
| `fill.py` | generative inpaint + hard composite |
| `dashboard.py` | rerun logging (3D, frustums, video streams, timeline) |
| `geometry.py` | pose math: `look_at_c2w`, `w2c_from_c2w`, `project_points`, camera centers |
| `metrics.py` | PSNR / SSIM / LPIPS for the benchmark (see BENCHMARKING.md) |
| `remote.py`, `runpod_api.py` | HTTP offload of the CUDA-only stages to a RunPod GPU |
| `utils.py` | video IO, intrinsics, PLY, `.env` load |

Top level: `run.py` (orchestrator, modes upload/live), `benchmark.py` (quantitative eval),
`app.py` (Gradio GUI), `data.py` (Ego-Exo4D fetch), `data_egoexor.py` (EgoExOR fetch).

## Coordinate convention (LOCKED)

All extrinsics / viewmats are **world-to-camera (w2c)**, OpenCV axes (+x right, +y down,
+z forward). Ego poses are authored as camera-to-world (c2w) via `look_at_c2w`, then
inverted to w2c for rendering. Reconstruction cameras and ego cameras **must live in one
world frame** — this is the single most important invariant (see the registration note in
BENCHMARKING.md for why GT-ego benchmarking uses `--use-provided-geometry`).

## Compute model

No local CUDA on the dev Mac. The CUDA-only stages (VGGT reconstruct, gsplat render) are
offloaded over **HTTP** to a RunPod GPU pod (`remote.py` → `remote_server.py`); the rest
runs locally. With no pod reachable, `auto` degrades to monocular + CPU; explicit
`--method vggt` / `--render-backend gsplat` **hard-error** instead of silently degrading.
See `RUNPOD.md`.

## Degradation matrix

| stage | CUDA path | fallback | flagged |
|-------|-----------|----------|---------|
| reconstruct | VGGT multi-view | Depth-Anything-V2 monocular 2.5D | dashboard `[DEGRADED]` |
| render | gsplat | numpy CPU z-buffer splatter | dashboard `[DEGRADED]` |
| fill | SDXL-inpaint | OpenCV Telea inpaint | — |

## Out of scope

No model fine-tuning. No 3D-space generative inpainting (no Gaussian optimization into
holes) — the fill runs in 2D on rendered ego frames only, then hard-composites so
geometry-true pixels are never altered. Real-time is not required (live mode runs slow).
