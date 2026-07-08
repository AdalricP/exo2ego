# Benchmarking exo→ego synthesis

## Which benchmark, and the honest caveat

Our task maps to the **Ego-Exo4D "Relations → Translation → Ego clip generation"**
benchmark: *synthesize the target egocentric clip from an exocentric clip.* Its reported
metrics are **PSNR, SSIM, LPIPS** (plus DISTS and CLIP-sim).

- Task & metrics: <https://docs.ego-exo4d-data.org/benchmarks/relations/translation/>
- Ego-Exo4D paper: <https://arxiv.org/pdf/2311.18259>
- Metric set reference (Exo2EgoSyn): <https://arxiv.org/pdf/2511.20186>

**Caveat — we are off the strict protocol on purpose.** The official ego-clip-generation
variant (a) computes metrics *inside a ground-truth object mask*, and (b) **forbids depth
maps, point clouds, IMU, and SLAM** as input — *except* a variant that may use ego camera
pose. Our method is fundamentally a 3D-reconstruction renderer: it **uses a reconstructed
point cloud and the ego pose**. So we report the **full-frame, pose-providing-variant**
numbers and label them as such. They are directly comparable *across our own runs* and to
other reconstruction-based methods; they are **not** a like-for-like leaderboard entry
against the masked, geometry-free baselines. Don't quote them as a leaderboard score.

## What the harness measures

`benchmark.py` drives the virtual ego camera along the **ground-truth ego trajectory**
(`--use-gt-ego`), renders, and compares the predicted ego frames to the real ego video:

```
exo video ─► reconstruct ─► render at GT ego pose ─► predicted ego frames
                                                          │  compare (PSNR/SSIM/LPIPS)
real ego video ──────────────────────────────────────────┘
```

Driving at the GT pose is what makes PSNR/SSIM meaningful — predicted and truth share a
viewpoint, so error is reconstruction/render error, not a viewpoint mismatch. (With the
heuristic ego camera the frames don't align and pixel metrics are meaningless — use the
heuristic only for the qualitative triptych.)

## Running it

```bash
# synthetic pair (pixel-aligned GT we ship) — validates the whole loop
python benchmark.py --input data/synth_exo.mp4 \
    --gt data/synth_ego.mp4 --gt-ego-pose data/synth_ego_pose.npz \
    --method monocular --render-backend cpu

# score an already-rendered out/ego.mp4 without re-running the pipeline
python benchmark.py --skip-run --gt data/synth_ego.mp4

# batch over many takes (CSV rows: exo_video,ego_video,ego_pose_npz)
python benchmark.py --manifest out/egoexo_takes.csv

# real Ego-Exo4D take (after data.py; see EGOEXO4D.md) — same-world-frame geometry
python benchmark.py --input data/exo.mp4 --gt data/ego.mp4 \
    --gt-ego-pose out/ego_pose.npz --use-provided-geometry \
    --method vggt --render-backend gsplat
```

Outputs:
- `out/benchmark/report.json` — per-take + per-frame metrics, observability verdict, config.
- `out/benchmark/report.md` — summary table (means across takes in batch mode).

## Metrics (`src/metrics.py`)

| metric | meaning | direction | impl |
|--------|---------|-----------|------|
| PSNR | pixel fidelity (dB) | higher ↑ | analytic (identical → capped 100) |
| SSIM | luminance/contrast/structure | higher ↑ ([-1,1]) | scikit-image |
| LPIPS | learned perceptual distance | lower ↓ | `lpips` (AlexNet), CPU ok |
| DISTS, CLIP-sim | (optional) perceptual | — | wired only if deps installed |

All take RGB uint8 frames; predicted is resized to GT per-frame; an optional boolean mask
restricts evaluation to a region (for the strict masked variant). LPIPS weights download
once (~233 MB) on first use; `--no-lpips` skips it.

## The frame-alignment requirement (important)

For real Ego-Exo4D takes there are **two world frames**: our reconstruction's (arbitrary,
up to a similarity transform) and Ego-Exo4D's metric trajectory frame. The GT ego pose
lives in Ego-Exo4D's frame. To compare fairly you must put scene and ego pose in **one**
frame. Two options:

1. **`--use-provided-geometry` (recommended for benchmarking).** Load Ego-Exo4D's own
   scene point cloud + exo cameras *and* its ego trajectory — all already in the Ego-Exo4D
   world frame. No registration needed; GT pose and scene align by construction. This
   isolates render/placement quality from reconstruction-frame ambiguity.
2. **Reconstruct + register.** Run VGGT, then estimate a similarity transform (scale, R, t)
   aligning reconstruction cameras to Ego-Exo4D exo cameras, and map the ego trajectory
   through it. Harder; needed only to benchmark the *reconstruction-from-exo* path itself.

`data.py` writes both `out/provided_geometry.npz` (scene + exo cams) and `out/ego_pose.npz`
(ego trajectory) in the Ego-Exo4D frame — see EGOEXO4D.md.

## Real Ego-Exo4D results (first run) & what the number means

First real take benchmarked: **`cmu_bike01_2`** (Bike Repair / Remove a Wheel), using
`--use-provided-geometry` (Ego-Exo4D semidense cloud + GT ego trajectory, one world frame).

| take | PSNR↑ | SSIM↑ | notes |
|------|------:|------:|-------|
| cmu_bike01_2 | ~10.8 dB | ~0.06 | full-frame & GT-valid-masked are both low |

**The low number is real, and it's informative — not a harness bug.** We verified the
geometry is correct by rendering the same cloud from the *exo* GoPro pose: it reproduces
the exo video almost exactly (cloud, colors, world frame, projection all good). The ego
score is low for three structural reasons, in order of impact:

1. **Camera-model mismatch.** Aria RGB is a strong circular *fisheye*; our renderer is
   *pinhole*. Even masking the black surround (`--mask-black`), the GT's curved geometry
   doesn't align with a rectilinear render. **Fix (next):** rectify GT fisheye → pinhole
   (or render through the fisheye model). Needs the `FisheyeRadTanThinPrism` params we
   already parse, or a working `projectaria_tools` (its native module is broken on the
   dev Mac's Py3.9 wheel).
2. **Dynamic foreground.** The ego view is dominated by the wearer's hands and the
   bike part being manipulated, ~0.5 m away. The semidense map is *static* — it never
   contains them — so the most important pixels can't be reconstructed. This is the core
   exo→ego difficulty and matches the "predicted ≠ truth" observation.
3. **Sparse/holey render** of a 350k-point cloud from a close viewpoint.

So this run establishes the **plumbing + an honest baseline**, not a good score. The
headroom is items 1–2.

### Ego pose caveat (gravity-up roll)
The Aria RGB is mounted ~90° rotated; the calibrated camera *roll* is unreliable for a
pinhole render (a pure roll fix leaves the view incoherent — verified empirically). The
converter (`src/egoexo_geometry.py`) rebuilds each ego pose as a **level** camera at the
true eye position looking along the true gaze forward, with roll fixed by gravity
(`gravity_world = [0,0,-9.81]` ⇒ world up = +Z). This keeps eye position + gaze yaw/pitch
and drops only the (small) head roll.

## Where we stand vs the Ego-Exo4D paper & SOTA

**Two protocols share the name "translation," and they differ:** the *official leaderboard*
computes metrics **inside the GT ego mask**; *every research paper* (4Diff, Exo2EgoSyn,
Syn2Seq, EgoExo-Gen…) reports **full-frame** on its own crop+resize-to-256² split. **None of
them fisheye-rectify** — they feed cropped/resized Aria frames. So our fisheye-rectified,
full-frame numbers are *not* a like-for-like leaderboard entry; treat the table as context.

| method | type | trained? | PSNR↑ | SSIM↑ | LPIPS↓ | protocol |
|--------|------|:--------:|------:|------:|-------:|----------|
| Ego-Exo4D **DiT-pix** (official) | diffusion | ✅ | 16.1 | 0.59 | 0.46 | masked region, 256² |
| Ego-Exo4D **pix2pix** (official) | GAN | ✅ | 16.4 | 0.42 | 0.50 | masked region, 256² |
| **4Diff** (ECCV'24) | diffusion+3D | ✅ | 16.65 | 0.592 | 0.349 | full-frame 256², own split |
| 4Diff: GNT baseline | NeRF | ✅ | 14.61 | 0.538 | 0.482 | full-frame 256² |
| **Exo2EgoSyn** (2511.20186) | diffusion video | ✅ | ~15.7 | ~0.46 | ~0.45 | full-frame 256², 4 cat. |
| **Syn2Seq** (2604.13793) | diffusion | ✅ | 14.4–16.7 | 0.45–0.57 | 0.48–0.59 | full-frame 256², 3 cat. |
| EgoExo-Gen (2504.11732) | diffusion video-pred | ✅ | 18.40 | 0.537 | 0.311 | full-frame 256², *first ego frame given* |
| **exo2ego (ours), CPU-splat raw** | **reconstruction, training-FREE** | ❌ | 10.5 | 0.077 | 0.847 | full-frame 256², rectified+masked, `cmu_bike01_2`, 2.5M-pt cloud |
| **exo2ego (ours), CPU-splat + exposure-aligned** | **reconstruction, training-FREE** | ❌ | 15.0 | 0.541 | 0.629 | same, + global photometric alignment (see below) |
| **exo2ego (ours), gsplat raw** | **reconstruction, training-FREE** | ❌ | 12.9 | 0.542 | 0.763 | same cloud, gsplat render (dense, 0% holes) instead of CPU point-splat |
| **exo2ego (ours), gsplat + exposure-aligned** | **reconstruction, training-FREE** | ❌ | 15.0 | 0.584 | 0.652 | best geometric config |

### gsplat vs CPU point-splat — dense, but the metric outruns perception (2026-07-01)
Replacing the CPU z-buffer point-splatter with **gsplat** (Gaussian rasterization on a RunPod
3090, offloaded via the `/render` endpoint) fixes the *sparsity*: the CPU splat renders the
close ego view as **confetti** (raw SSIM 0.08) because hard disks of capped radius can't cover
the gaps; gsplat blends them to **0% holes** and lifts raw SSIM 0.08 → 0.54, raw PSNR 10.5 → 12.9.
BUT: our Gaussians are synthesized from raw points with a single uniform scale (`median_nn`,
opacity 1), so from ~0.5 m the soft overlapping splats **average into a low-contrast wash**
(pixel values crammed in a ~20-level band) — dense but not crisp scene content. It reads as a
flat brown panel next to the true ego. That it still scores SSIM 0.54/0.58 is the point: **SSIM
rewards blurry estimates** (4Diff makes exactly this critique), so the *metric* says "~58%
similar" while the *eye* says "not similar." The perceptual ceiling is unchanged and structural:
the dynamic foreground (hands + manipulated wheel) and much of the ego's upper background are
simply **not in a static cloud**, and raw semidense points are not optimized Gaussians. Closing
that needs a **learned exo→ego prior** (video diffusion), not more geometry — see the SOTA rows.

Diffusion hole-fill (SDXL-inpaint, also offloaded via a new `/fill` endpoint) was wired and run
end-to-end, but is **moot on the gsplat render (0% holes)** and near-moot on the CPU render (the
hole mask under-detects the dotty gaps). Fill helps disocclusion holes; it does not manufacture
the unobserved foreground.

### Exposure alignment closes most of the gap — and says where the *real* gap is
The raw render carries the **exo GoPro's ISP tone** (brightness/contrast/white-balance);
the GT is a different physical sensor (Aria), so a large *global* tone offset sits on top
of the geometry. Correcting it — a single per-channel gain+bias fit once over the whole
clip on the valid region (`--align-photometric global`; the fitted gain is ~0.05–0.07, i.e.
the raw render is ~15–20× too hot) — is standard cross-camera NVS practice (per-image affine
in NeRF-W, Mip-NeRF 360) and moves **no geometry**. It lifts the take from **10.5 / 0.077 /
0.847 → 15.0 / 0.541 / 0.629**, i.e. into the *trained*-diffusion SOTA band on PSNR/SSIM
(DiT-pix 16.1 / 0.59; 4Diff 16.65 / 0.592) — from a **training-free geometric** method.
The benchmark always reports the raw score alongside; nothing is hidden. Reading it honestly:
- The huge SSIM jump (0.08→0.54) means most of the *raw* penalty was a trivial global tone
  mismatch (an ISP artifact), **not** structural failure — the geometry was already right.
- **LPIPS still lags (0.63 vs SOTA ~0.35–0.46).** Perceptual distance is where the *actual*
  ceiling shows: the dynamic foreground (hands + manipulated part) a static cloud can't
  contain. Exposure alignment can't fabricate structure, and it doesn't — exactly as
  docs/PROOF.md predicts. This is the honest residual, and it's a hard ceiling for any
  purely-geometric method (which is *why* the field uses diffusion).

Density ablation (same take, rectified+masked): 350k pts → 10.6 / 0.050 / 0.854;
2.5M pts → 10.5 / **0.077** / 0.847. 7× more points only nudges SSIM and leaves PSNR/LPIPS
flat — so holes are *not* the dominant gap; the **dynamic foreground** is (see below).

**Reading this honestly:**
- **We are the only training-free, purely-geometric entry.** Every SOTA method is a *trained*
  diffusion (or NeRF/GAN) model. They *hallucinate* the unseen ego content (hands, the
  manipulated object); we can only render what the static reconstruction contains.
- On Ego-Exo4D, **SOTA itself is low** — PSNR ~14–17, SSIM ~0.37–0.59, LPIPS ~0.35–0.6 — because
  the task is underdetermined (occlusion + hallucination). 4Diff explicitly calls PSNR/SSIM
  "suboptimal… they favor blurry estimates" and reports gains in LPIPS/DISTS.
- Our gap to SOTA is driven, in order, by: (1) the **dynamic foreground** a static cloud can't
  contain — hands + the manipulated object dominate the ego frame (a hard ceiling for *any*
  geometric method; this is *why* the field uses diffusion); (2) residual pose/color error;
  (3) **render holes** — which we expected to matter most but the density ablation (above) shows
  it doesn't: 7× more points barely moved the metric.
- Two ablations isolate the cause: **fisheye rectification** fixed geometry alignment yet moved
  the metric ~nothing; **7× point density** only lifted SSIM 0.05→0.08. Neither the camera model
  nor hole-filling is the bottleneck — the unobservable foreground is.

**Takeaway:** as a training-free geometric baseline, exo2ego sits below the trained diffusion
SOTA on pixel metrics, and the proof in docs/PROOF.md says *why a geometric method must*: the
foreground that dominates the ego frame is unobserved, so it's unrecoverable without a learned
prior. The contribution is the identifiability framing + a reproducible geometric baseline +
GT-pose-driven evaluation, not a leaderboard win.

Source numbers: Ego-Exo4D (arXiv 2311.18259v4, Table 5b); 4Diff (ECCV 2024); Exo2EgoSyn
(2511.20186); Syn2Seq (2604.13793); EgoExo-Gen (2504.11732). EgoWorld (2506.17896) and
Exo2Ego/Luo (2403.06351) report ~25–31 dB but on **easier tabletop datasets (H2O/TACO/Assembly101),
not Ego-Exo4D** — don't calibrate against those.
