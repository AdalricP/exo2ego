# exo2ego

Turn third-person video into first-person video by reconstructing a live 3D scene and
re-rendering it from a virtual ego camera, with a generative model filling the holes.

```
exo video ──▶ ingest ──▶ reconstruct (3D) ──▶ ego camera path ──▶ render ego ──▶ fill ──▶ ego video
                                                       └────────────── rerun dashboard ──────────────┘
```

## Interactive 3D scene + placeable camera

Reconstruct the scene from exo footage, then **fly around it and place a camera anywhere**
to render the view from that pose:

```bash
python run.py --mode upload --input data/synth_exo.mp4 --no-spawn   # build the scene
./gui scene                                                         # http://127.0.0.1:8080
```
Drag the camera gizmo, hit **Render from camera** to synthesize that view, add keyframes
and **Render path → video** for a fly-through (`out/freecam.mp4`). Locally the render is
the CPU splatter; on a CUDA box it's gsplat — same placement UI.

## exo → ego, with predicted-vs-true comparison

The pipeline reconstructs 3D **from the exo video alone** (monocular depth, or VGGT for
multi-view) and renders the first-person view. `--use-provided-geometry` is the opposite
— it *skips* reconstruction and uses a dataset's own point cloud (for isolating render
correctness). For a real "did it work" check, compare against ground-truth ego:

```bash
# synthetic pair (exo + true ego + known ego pose) — cleanest aligned demo
python tests/make_synthetic.py --out data/synth_exo.mp4 --frames 30
python run.py --mode upload --input data/synth_exo.mp4 \
    --gt data/synth_ego.mp4 --use-gt-ego --gt-ego-pose data/synth_ego_pose.npz
# -> out/comparison.mp4 = [ EXO | EGO-PREDICTED | EGO-TRUE ]
```
In the app, the **▶ Synthetic exo→ego demo** button does this in one click.

`--use-gt-ego` renders from the *true* ego pose so predicted and true share a viewpoint
(a fair comparison). Without a GT pose (e.g. EgoExOR, which ships ego video but not
pose), the ego camera is heuristic, so EGO-PREDICTED won't align with EGO-TRUE — the
triptych still shows all three.

## Benchmark (quantitative exo→ego)

Measure synthesis quality with the **Ego-Exo4D Translation** metrics (PSNR, SSIM, LPIPS).
The harness drives the ego camera along the *ground-truth* ego trajectory so predicted and
true share a viewpoint, then scores frame-by-frame:

```bash
# synthetic pair (pixel-aligned GT we ship) — validates the whole loop
python benchmark.py --input data/synth_exo.mp4 \
    --gt data/synth_ego.mp4 --gt-ego-pose data/synth_ego_pose.npz

# real Ego-Exo4D take (same-world-frame geometry; see docs/EGOEXO4D.md)
python benchmark.py --input data/exo.mp4 --gt data/ego.mp4 \
    --gt-ego-pose out/ego_pose.npz --use-provided-geometry \
    --method vggt --render-backend gsplat
```
Writes `out/benchmark/report.{json,md}`. Caveat: we use a reconstructed point cloud + ego
pose, so these are the *pose-providing, full-frame* numbers — comparable across our runs,
**not** a like-for-like leaderboard entry. See [docs/BENCHMARKING.md](docs/BENCHMARKING.md).

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — pipeline, modules, coordinate convention, degradation matrix.
- [docs/BENCHMARKING.md](docs/BENCHMARKING.md) — metrics, protocol, the off-leaderboard caveat, frame alignment.
- [docs/EGOEXO4D.md](docs/EGOEXO4D.md) — license/keys, download, GT-ego-pose conversion.
- [docs/PROOF.md](docs/PROOF.md) — identifiability proof, why backshots don't work, the observability gate.
- `CLAUDE.md` — verified upstream APIs + locked conventions · `RUNPOD.md` — GPU offload · `PLAN.md` — plan.

## Just start the app (GUI)

```bash
./gui                       # launches the web app at http://127.0.0.1:7860
```
Leave it open: upload an exo video, set options, click **Run**, watch the ego video
appear, then **Open 3D scene** to pop the rerun 3D viewer. The **Live** tab replays a
file as a fake live feed and streams into rerun.

Other launcher shortcuts:
```bash
./gui view                  # open the last 3D recording (out/session.rrd) in rerun
./gui --mode upload --input data/exo.mp4   # straight CLI pipeline (passes to run.py)
```

> The web page is the control panel + ego-video output. The **3D scene** is the rerun
> *viewer* (a native window) — "Open 3D scene" launches it. rerun is a visualizer, not
> a button-driven app, so the app wraps it.

## Quick start (CLI)

```bash
# 1. install (clones VGGT + Depth-Anything-V2, pins deps). Best on a CUDA box.
bash setup.sh

# 2. put a third-person clip at data/exo.mp4  (and optionally data/ego.mp4 = GT ego)

# 3. upload mode — writes out/ego.mp4 and opens the dashboard
python run.py --mode upload --input data/exo.mp4

# 4. live mode — replays the file as a fake live feed, streams exo+ego+3D live
python run.py --mode live --source data/exo.mp4 --loop-source

# 5. turn the generative gap-fill on
python run.py --mode upload --input data/exo.mp4 --fill
```

No CUDA? It still runs: reconstruction falls back to monocular depth and rendering to a
CPU point-splatter. The dashboard title shows **[DEGRADED]** so you know.

## Ego-Exo4D data

```bash
python data.py            # prints the one license step + halts, or auto-downloads
python data.py --takes 2  # once AWS creds are set, pulls 2 takes (video+poses+cloud)
```

### EgoExOR — real paired ego+exo, no license (available now)
[EgoExOR](https://github.com/ardamamur/egoexor) (Apache-2.0) is wired as a second data
source. It remote-slices a take from HuggingFace (no multi-GB download):
```bash
python data_egoexor.py --h5 miss_4.h5 --start 200 --num 24   # MISS takes have point clouds
python run.py --mode upload --use-provided-geometry --gt data/ego.mp4
```
This writes `data/exo.mp4`, `data/ego.mp4` (ground-truth ego), and a world-frame point
cloud, then renders the ego view from the *provided* geometry (skips VGGT) so you can
isolate ego-placement/render correctness. Note: EgoExOR gives GT ego *video* but not a
per-frame ego *pose*, so the synthesized view won't pixel-align with the GT (use
Ego-Exo4D for true GT-ego-pose validation).

Until the Ego-Exo4D license lands you are **not blocked** — use EgoExOR or a local video.
Once data is present:

```bash
# validate ego placement using the dataset's own geometry (skip VGGT)
python run.py --mode upload --use-provided-geometry --use-gt-ego   # (wired when data lands)
```

## Key flags
`--mode upload|live` · `--input` · `--source` · `--fill` · `--stride` · `--frames`
`--method auto|vggt|monocular` · `--render-backend auto|gsplat|cpu`
`--use-provided-geometry` · `--use-gt-ego` · `--no-spawn`

## Layout
`run.py` orchestrator · `benchmark.py` quantitative eval · `data.py` Ego-Exo4D fetch ·
`data_egoexor.py` EgoExOR fetch · `app.py` GUI · `src/` stages (`ingest`, `observability`,
`reconstruct`, `ego_camera`, `render_ego`, `fill`, `dashboard`, `geometry`, `metrics`,
`remote`, `runpod_api`, `utils`) · `proofs/` Lean identifiability proof · `docs/` ·
`tests/` pure-numpy smoke tests · `CLAUDE.md` verified APIs + conventions · `PLAN.md`.

## Status
Pipeline + both modes + dashboard + fill are built; geometry/render math is unit-tested;
the benchmark harness (PSNR/SSIM/LPIPS) and the Lean identifiability proof + runtime
observability gate are in place and validated on the synthetic GT pair. RunPod HTTP offload
runs VGGT + gsplat on a GPU pod (RUNPOD.md). Real Ego-Exo4D GT-ego-pose benchmarking is
wired pending AWS keys (docs/EGOEXO4D.md). CUDA paths were validated live on a RunPod A40.
```
python3 tests/smoke_geometry.py && python3 tests/smoke_render.py
```
