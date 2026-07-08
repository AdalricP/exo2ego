# Ego-Exo4D setup & GT-ego benchmarking

Ego-Exo4D ships, per take: synchronized **exo** + **ego** video, the **ego camera
trajectory** (Aria MPS closed-loop), camera **calibration**, and a scene **point cloud**
(MPS semi-dense points). The trajectory is the unlock EgoExOR lacked — it lets us drive
the virtual ego camera along the *true* head path and benchmark pixel-aligned
(see BENCHMARKING.md).

## 1. One manual step: license + AWS keys

1. Sign the license at <https://ego-exo4d-data.org/> → "Get the Data".
2. You'll receive an `AWS_ACCESS_KEY_ID` + `AWS_SECRET_ACCESS_KEY`.
3. Provide them either way:
   ```bash
   export AWS_ACCESS_KEY_ID=...
   export AWS_SECRET_ACCESS_KEY=...
   # or: aws configure   (writes ~/.aws/credentials)
   ```
   You can also drop them in `.env` (gitignored) — `src/utils.load_dotenv()` picks them up.

## 2. Install the downloader

```bash
.venv/bin/pip install ego4d --upgrade   # provides the `egoexo` CLI
```

## 3. Download a few takes (not the whole dataset)

```bash
python data.py --takes 2          # metadata → pick tabletop takes → pull video+traj+cloud
# or explicit UIDs after inspecting data/egoexo/takes.json:
python data.py --uids <uid1> <uid2>
```

`data.py` downloads **only** the chosen takes (metadata first to pick them), pulling the
exo+ego video, `take_trajectory`/trajectory, `point_cloud`, and `captures` (calibration).
Prefer **tabletop procedural** takes (cooking, bike repair) — static-ish scene, good
reconstruction, face often visible → passes the observability gate.

## 4. What data.py produces (for the benchmark)

Both in the **Ego-Exo4D world frame** so scene and ego pose align by construction:

| file | contents |
|------|----------|
| `data/exo.mp4` | one exo camera's video (third-person input) |
| `data/ego.mp4` | the ego (Aria RGB) video — ground truth |
| `out/provided_geometry.npz` | scene point cloud + exo camera K, [R\|t] (w2c) |
| `out/ego_pose.npz` | per-frame ego pose: `extrinsics` (w2c), `intrinsics`, `image_hw` |

`out/ego_pose.npz` is the format `--use-gt-ego` / `--gt-ego-pose` consume (same as
`tests/make_synthetic.py`).

### 4b. Build the geometry + GT pose from a take

`src/egoexo_geometry.py` reads a downloaded take and writes everything in one command
(verified on `cmu_bike01_2`, 2026-06-28):

```bash
python -m src.egoexo_geometry data/egoexo/takes/cmu_bike01_2 --frames 48 --max-pts 350000
```
It:
- loads `closed_loop_trajectory.csv` (`T_world_device`, 1 kHz, trimmed to the take),
- reads the Aria `camera-rgb` calib from `online_calibration.jsonl`
  (`T_device_camera` + focal), composes `T_world_camera = T_world_device · T_device_camera`,
- **colorizes** the colorless semidense cloud by projecting it into the exo GoPro views
  with the exact `cv2.fisheye` (Kannala-Brandt) model (≈98% of points get color),
- writes `out/provided_geometry.npz`, `out/ego_pose.npz`, and copies the videos.

Ego pose caveat: the Aria RGB is mounted ~90° rotated and is a strong fisheye; we render
**pinhole**, so we rebuild each ego pose as a *level* camera (roll fixed by gravity,
`world up = +Z`) looking along the true gaze. See docs/BENCHMARKING.md.

## 5. Benchmark a real take

```bash
python benchmark.py --input data/exo.mp4 --gt data/ego.mp4 \
    --gt-ego-pose out/ego_pose.npz --use-provided-geometry \
    --method monocular --render-backend cpu --mask-black
```

`--use-provided-geometry` uses Ego-Exo4D's own cloud + cameras, so scene and GT ego pose
share a world frame — the cleanest fair comparison (no registration). `--mask-black`
excludes the fisheye black surround from the metric. First-run numbers and the (large)
caveats — fisheye-vs-pinhole, dynamic foreground — are in docs/BENCHMARKING.md. To
benchmark the full reconstruct-from-exo path instead, drop `--use-provided-geometry` and
set `--method vggt`; that additionally needs registering the reconstruction frame to
Ego-Exo4D's (see BENCHMARKING.md "frame-alignment").

## Notes / gotchas

- The observability gate runs at ingest; tabletop takes with a visible face pass, pure
  back-of-head takes are flagged `impossible` (the proof's `backshots_dont_work`).
- CUDA stages (VGGT, gsplat) offload to RunPod over HTTP — see RUNPOD.md. The downloader
  and metric scoring run locally.
- Until keys are set you are not blocked: use `data_egoexor.py` (EgoExOR, Apache-2.0, no
  license) or the synthetic pair for everything except true GT-ego-pose alignment.
