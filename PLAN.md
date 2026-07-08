# exo2ego — Project Plan

## Goal
Convert third-person video (Ego-Exo4D) to first-person video by reconstructing a 3D scene and rendering it from a virtual first-person camera, with gap-fill to inpaint occlusions.

## Architecture
**Input:** Multi-view third-person video or single-camera footage from Ego-Exo4D.

**Core pipeline:**
1. **Ingest** → sample frames, detect camera topology (single vs. multi-view).
2. **Reconstruct** → VGGT feed-forward 3D reconstruction (cameras + depth + point cloud). Fallback to monocular depth (Depth-Anything-V2) if no parallax.
3. **Ego camera** → place a virtual first-person camera in world-frame using heuristics (action centroid, offset, smooth path). Optional GT override.
4. **Render ego** → rasterize 3D scene from ego view → RGB + alpha + depth. Binary hole mask from alpha threshold + invalid depth.
5. **Gap-fill** → run SDXL-inpainting or FLUX Fill [dev] on holes, then hard composite: final = render×(1−mask) + gen×mask. Toggleable.
6. **Dashboard** → rerun visualization: exo video, ego video, 3D point cloud/Gaussians, camera frustums, shared timeline.

**Coordinate frames:** All geometry (reconstruction, poses, rendering) live in world-frame. Ego poses must align with reconstruction frame of reference.

## Two Runtime Modes
- **Mode A (upload):** `run.py --mode upload --input data/exo.mp4` → writes `out/ego.mp4`, opens dashboard.
- **Mode B (live):** `run.py --mode live --source <webcam|rtsp|file-as-live>` → streams ego render + 3D scene into dashboard in real-time.

## Stage List (Build order)
1. **Env + ingest + reconstruct** → verify point cloud in rerun.
2. **Ego camera + render** → raw ego video with holes, dashboard visualization.
3. **Full dashboard** → exo, ego, 3D, frustums on shared timeline.
4. **Mode A end-to-end** → upload path green.
5. **Mode B end-to-end** → live path green.
6. **Gap-fill integration** → inpainting + hard composite.

## Key Design Decisions
- **Reconstruction:** VGGT (feed-forward, fast) as default; AnySplat optional for Gaussians. Fallback to monocular depth for static single-camera footage.
- **Rendering:** gsplat for rasterization (exposes alpha + depth for masking).
- **Gap-fill:** SDXL-inpainting (fast, easy) for v0; FLUX as drop-in replacement later. Hard composite only — do not optimize 3D Gaussians into holes.
- **Visualization:** rerun (timeline-aware, real-time friendly); viser fallback.
- **Data:** Ego-Exo4D with one-time license; fallback to local video or monocular depth if credentials pending.

## Risks & Mitigations
| Risk | Mitigation |
|------|-----------|
| CUDA/VRAM constraints | Downsample frames, limit frame count; loud fallback to monocular. |
| Ego-frame misalignment | Early validation: render GT ego if available; compare vs. synthetic ego visually. |
| Reconstruction collapse (degenerate) | Explicit assertions, clear diagnostics, fallback to monocular. |
| Static single-camera footage | Detect (low parallax → no triangulation); warn in dashboard. |
| Model dependency drift | Read each repo README before code; pin versions in requirements.txt. |
| Real-time performance | Live mode must *work* (any FPS); optimize later. |
| Gap-fill seams | Hard composite + feathering; toggle off if needed. |

## Out of Scope (Explicitly Not Done)
- Fine-tuning or post-training any model.
- Real-time optimization (live mode runs slow, that's OK).
- **3D-space generative inpainting (Gaussian optimization into holes).** BOUNDARY:
  the gap-fill model runs in **2D on rendered ego frames only**, then we hard-composite
  back so geometry-true pixels are never altered. We do NOT optimize Gaussians into holes.

## Implementation Notes / Deviations
- **Render backends:** spec named gsplat (CUDA). To honor "SOMETHING always renders"
  on a no-CUDA box (the dev Mac), `render_ego.py` adds a pure-numpy CPU z-buffer point
  splatter as an auto-fallback. gsplat is still the high-quality CUDA path. The
  dashboard title flags DEGRADED when CPU/monocular is in use.
- **Fill fallback:** if the SDXL pipeline can't load (no GPU), `fill.py` degrades to
  OpenCV Telea inpaint so the stage stays functional; still hard-composited.
- **APIs were read from upstream repos before coding** (see CLAUDE.md "Verified APIs"):
  VGGT, gsplat, Depth-Anything-V2, rerun, diffusers, egoexo CLI. The VGGT inference
  path is best-effort and must be re-verified on the first CUDA run (no local GPU).

## Acceptance Criteria
- [ ] `run.py --mode upload --input data/exo.mp4` writes `out/ego.mp4` + opens dashboard.
- [ ] Dashboard shows exo, ego, 3D point cloud, camera frustums on a scrubable timeline.
- [ ] `run.py --mode live --source <file>` streams ego view + 3D in real-time.
- [ ] Gap-fill model is integrated, toggleable, with hard composite.
- [ ] Data acquisition is fully automated except one-time license signature.
- [ ] Monocular fallback works (no Ego-Exo4D dataset required for demo).
