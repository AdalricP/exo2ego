# exo2ego — Development Notes

## Assumptions
- **No Ego-Exo4D license yet** (coming in ~2 days). Build with local test videos: `data/exo.mp4` (third-person input) and `data/ego.mp4` (ground-truth first-person for validation).
- **No local CUDA GPU.** Cloud GPU (RunPod RTX4090) for final inference. Local dev uses CPU fallback / mock when needed.
- **Monocular fallback strategy:** If input is single-camera or has no parallax, use Depth-Anything-V2 to unproject to a 2.5D point cloud. This unblocks testing without multi-view parallax.
- **Hard composite only:** Gap-fill renders inpainted pixels; they're composited over known (non-hole) pixels. No 3D Gaussian optimization into holes (out of scope).

## Data Paths
- **Input:** `data/exo.mp4` (third-person video), `data/ego.mp4` (ground-truth first-person, optional, for validation).
- **Intermediates:** `out/frames/`, `out/depth/`, `out/point_cloud.ply`, `out/ego_raw.mp4` (before gap-fill), `out/ego_filled.mp4` (after gap-fill).
- **Dashboard:** Real-time rerun logs to `out/rerun_data` (auto-opened in browser).

## Coordinate Frames
- **World frame:** The fixed 3D coordinate system for the scene.
- **Camera frame:** Each exo camera and the ego camera have their own [R|t] (rotation + translation from world to camera).
- **Pixel frame:** 2D image coordinates (u, v).

**Key:** Ego poses and reconstruction must live in the same world frame. If using GT Ego-Exo4D poses (--use-gt-ego), ensure they're in the same frame as the reconstructed point cloud.

## Module Overview
1. **ingest.py** → sample frames from input video, detect single-camera vs. multi-view topology.
2. **reconstruct.py** → VGGT for multi-view reconstruction; fallback to Depth-Anything-V2 for monocular. Output: point cloud (world-frame) + per-frame intrinsics K and extrinsics [R|t].
3. **ego_camera.py** → place virtual ego camera in world-frame. Default: heuristic (action centroid + offset). Optional: load GT Ego-Exo4D ego poses.
4. **render_ego.py** → rasterize scene from each ego pose using gsplat. Output: RGB, alpha, depth. Compute hole mask from alpha threshold + invalid depth.
5. **fill.py** → run SDXL-inpainting or FLUX Fill [dev] on holes. Hard composite: final = render×(1−mask) + inpainted×mask.
6. **dashboard.py** → log to rerun: exo video, ego (rendered + optional GT), 3D point cloud, camera frustums, timeline.
7. **run.py** → CLI orchestration. Modes: upload, live. Stages: ingest → reconstruct → ego_camera → render → fill → dashboard.

## When Ego-Exo4D License Arrives
1. Add `data.py` that checks for credentials and auto-downloads.
2. Wire `data.py` into `run.py` as stage 0 (before ingest).
3. `reconstruct.py --use-provided-geometry` loads Ego-Exo4D poses + scene point cloud directly (skips VGGT, validates ego placement).
4. `run.py --use-gt-ego` loads real first-person poses from Ego-Exo4D for ground-truth comparison in dashboard.

## Build Order (Incremental Commits)
1. **Stage 1:** Env + ingest + reconstruct → point cloud in rerun. ✅ *Test with local exo.mp4 (monocular fallback).*
2. **Stage 2:** Ego camera + render → ego_raw.mp4 with holes. ✅ *Verify vs. GT ego.mp4.*
3. **Stage 3:** Full dashboard (exo + ego + 3D + frustums). ✅
4. **Stage 4:** Mode A (upload) end-to-end. ✅
5. **Stage 5:** Mode B (live) end-to-end. ✅
6. **Stage 6:** Gap-fill + hard composite. ✅

## Debugging Tips
- **Point cloud is empty or degenerate?** Check ingest frame count, check VRAM, fallback to monocular depth.
- **Ego camera placement looks wrong?** Render GT ego from `data/ego.mp4` poses; compare visually against synthetic ego.
- **Holes not being detected?** Check alpha threshold in render_ego.py; may need to lower if renderer has soft boundaries.
- **Live mode is slow?** Reduce frame resolution / frame count. Real-time is not a requirement for v0.

## End-to-end status (validated locally)
Ran on the Mac (Python 3.9 venv at `.venv`, MPS, no CUDA) on 2026-06-23:
- **Mode A (upload)** green end-to-end on `data/synth_exo.mp4`: ingest -> monocular
  DA-V2 reconstruct (307k pts) -> ego camera -> CPU render -> fill(off) -> dashboard
  (`out/session.rrd`). ~10s total. Outputs in `out/`.
- **Mode B (live)** green: 12 file-as-live frames, 3 rolling monocular scene updates.
- **22 smoke assertions pass**: geometry(9) + render z-buffer(7) + fill composite(6).
- Local subset installed via `requirements-local.txt` (NO gsplat — CUDA only). DA-V2
  cloned to `third_party/`, vits checkpoint in `checkpoints/`.
- Gotcha fixed: the ego-camera "facing" must come from the exo-cam->action vector, NOT
  a PCA axis of the cloud (PCA is unstable for a single-view 2.5D curtain -> aimed the
  camera edge-on -> 99.9% holes). With the fix, holes are ~29% (disocclusion only).
- Gotcha fixed: the fill seam is feathered INWARD (distance transform) so known pixels
  are byte-identical to the render (the spec's hard-composite invariant). A symmetric
  Gaussian feather leaked ~1/255 into known pixels.
- Run on a CUDA box: `setup.sh` + `requirements.txt` enable VGGT + gsplat + real SDXL.

## EgoExOR data path (data_egoexor.py) — no license, available now
EgoExOR (github.com/ardamamur/egoexor, Apache-2.0) is wired as a SECOND data source
alongside Ego-Exo4D (data.py), to unblock real paired ego+exo data without the license.
Verified against the real dataset on 2026-06-23:
- HF datasets `ardamamur/EgoExOR` (legacy 336²) / `TUM/EgoExOR` (HQ 1344²). Apache-2.0.
- Per take H5: `data/{PROC}/{n}/take/{m}` with `frames/rgb [F,cams,336,336,3]`,
  `point_cloud/{coordinates,colors} [F,2500,3]` (WORLD frame), `sources` group attrs
  (`source_count`, `source_i`) giving the camera-index -> name order.
- EGO (wearable) sources: head_surgeon, assistant, circulator, anesthetist.
  EXO sources: microscope, external_1..5, or_light, simstation, ultrasound.
- Exo calibration lives in the REPO (not the H5): data/calibration/exocentric/camera0k.json
  -> `value0/camera_pose/{translation{m00,m10,m20}, rotation{x,y,z,w}}` (c2w, world),
  `value0/color_parameters/{fov_x=fx, fov_y=fy, c_x, c_y, width=2048, height=1536}`.
  external_k -> camera0k.json. Scale intrinsics 2048×1536 -> 336² (anisotropic).
- data_egoexor.py REMOTE-SLICES (HfFileSystem + h5py range reads) only the chosen
  cameras/frames — extracting a take costs ~tens of MB, NOT the 6.6–38 GB full file.
- Output: data/exo.mp4, data/ego.mp4 (GT), out/provided_geometry.npz -> consumed by
  reconstruct.py `--use-provided-geometry`.
GOTCHAS (honest limits):
- Some takes (ultrasound_1) ship an ALL-ZERO point cloud. Use MISS takes. Adapter warns.
- Legacy point cloud is sparse (2500 pts/frame) -> sparse/dotty novel-view render.
  Aggregate more frames (pc_frames) or use HQ raw depth for density.
- EgoExOR exposes GT ego *video* + gaze, but NOT a per-frame ego *6DoF head pose*.
  So `--use-gt-ego` (drive the virtual cam along the REAL ego path) is NOT possible
  with EgoExOR legacy — our heuristic ego pose won't pixel-align with the GT ego video.
  For true GT-ego-pose validation, Ego-Exo4D (which ships ego trajectory) is the path.

## Ego-Exo4D data path — VERIFIED FORMATS (license now active, 2026-06-28)
License signed; AWS keys in `~/.aws/credentials`. `egoexo` CLI installed (`pip install ego4d`;
note it pins urllib3 1.26 which conflicts with gradio's urllib3~=2 warning — GUI still runs).
Download only chosen takes: `egoexo -o data/egoexo --parts metadata` then
`--parts take_trajectory take_point_cloud downscaled_takes/448 --uids <uid> -y`.
There is a `--benchmarks translation --splits val` filter = the official ego-clip-gen set.

Per-take files (verified on `cmu_bike01_2`, take_uid ed3ec638-8363-4e1d-9851-c7936cbfad8c):
- `frame_aligned_videos/downscaled/448/aria01_214-1.mp4` = EGO rgb (448², upright, strong
  FISHEYE circle). `camNN.mp4` = EXO GoPros (796×448). ego/exo share the frame-aligned
  timeline (same frame count, synchronized: ego frame i ≡ exo frame i).
- `trajectory/closed_loop_trajectory.csv`: `tracking_timestamp_us`, `t*_world_device`,
  `q*_world_device` (xyzw). 1 kHz, already TRIMMED to the take (span == video duration),
  so video frame i ↔ ts[0] + i/fps. `gravity_*_world = [0,0,-9.81]` ⇒ WORLD UP = +Z.
- `trajectory/online_calibration.jsonl`: per-frame `CameraCalibrations`; label
  `camera-rgb` gives `Projection.Params=[f,cx,cy,...]` (FisheyeRadTanThinPrism) and
  `T_Device_Camera{Translation, UnitQuaternion=[w,[x,y,z]]}` (scalar-FIRST, nested).
  Ego c2w = `T_world_device @ T_device_camera`.
- `trajectory/gopro_calibs.csv`: exo `t*_world_cam`,`q*_world_cam`(xyzw) + KANNALABRANDTK3
  intrinsics `intrinsics_0..7 = fx,fy,cx,cy,k0,k1,k2,k3` → exact `cv2.fisheye`. Native
  3840×2160; scale K by downscaled_H/2160.
- `trajectory/semidense_points.csv.gz`: `px,py,pz_world` (+`dist_std`), COLORLESS, world
  frame. ~10M pts; filter `dist_std<0.05`, subsample.

Wired in `src/egoexo_geometry.py`: builds `out/provided_geometry.npz` (semidense cloud
COLORIZED by projecting into exo GoPro fisheye views, ~98% covered) + `out/ego_pose.npz`.
GOTCHAS (verified empirically):
- Rendering the cloud from the EXO gopro pose reproduces the exo video exactly → cloud +
  world frame + colorization are correct. Use this as the registration sanity check.
- The Aria RGB ego pose: composing T_world_device@T_device_camera gives a camera whose
  ROLL is ~90° off for our PINHOLE renderer (native sensor is mounted rotated; a pure
  roll fix stays incoherent). FIX: rebuild ego pose as a LEVEL look_at(eye, eye+fwd,
  up=+Z) — keeps eye + gaze yaw/pitch, drops head roll. Coherent.
- Benchmark number is LOW (~10.8 dB) and that's REAL: ego is fisheye vs our pinhole
  render (use `--mask-black`), and the static cloud can't contain the dynamic foreground
  (hands/manipulated part ~0.5m) that dominates the ego view. Next: fisheye rectify/render.

## Verified APIs (read from upstream repos — do NOT re-guess these)
Verified on 2026-06-23 against the live repo READMEs/docs.

### VGGT (github.com/facebookresearch/vggt) — SOURCE install
```python
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map

model = VGGT.from_pretrained("facebook/VGGT-1B").to(device)   # weights from HF
images = load_and_preprocess_images(image_paths).to(device)   # [S,3,H,W]
with torch.no_grad(), torch.cuda.amp.autocast(dtype=dtype):
    preds = model(images)            # dict-like; or call individual heads
# extrinsics/intrinsics via pose_encoding_to_extri_intri(pose_enc, img_hw)
# world points via unproject_depth_map_to_point_map(depth, extrinsic, intrinsic)
```
- `dtype = bf16` if `cuda.get_device_capability()[0] >= 8` else `fp16`.
- Extrinsics are **w2c** (world->camera), OpenCV convention. Intrinsics in pixels.

### gsplat (github.com/nerfstudio-project/gsplat) — `pip install gsplat` (CUDA build)
```python
from gsplat import rasterization
colors, alphas, meta = rasterization(
    means, quats, scales, opacities, colors,   # Gaussians (N,3),(N,4),(N,3),(N,),(N,3)
    viewmats, Ks, width, height,               # viewmats=w2c [C,4,4], Ks [C,3,3]
    render_mode="RGB+ED",                      # RGB + expected(ray) depth
)
# colors: [C,H,W,4] -> RGB=colors[...,:3], depth=colors[...,-1]
# alphas: [C,H,W,1] -> alpha=alphas[...,0]   (USE THIS FOR HOLE MASK: alpha<thresh)
```
- gsplat renders **Gaussians**, not raw points. VGGT/monocular give points, so we
  synthesize isotropic splats: quats=identity, scale≈median-NN-dist, opacity≈1,
  color=source pixel. See render_ego.py.
- viewmats are **w2c** — same convention as VGGT extrinsics. Keep frames aligned.

### Depth-Anything-V2 (github.com/DepthAnything/Depth-Anything-V2) — SOURCE install
```python
from depth_anything_v2.dpt import DepthAnythingV2
model = DepthAnythingV2(**model_configs[encoder])   # encoder in vits/vitb/vitl
model.load_state_dict(torch.load(f'checkpoints/depth_anything_v2_{encoder}.pth'))
depth = model.infer_image(bgr_img)   # HxW numpy, RELATIVE (inverse) depth
```
- Output is **relative**, not metric — larger value = nearer. We invert+normalize to
  a usable z, pick an arbitrary scale, and unproject with assumed intrinsics. This is
  a 2.5D cloud from one view; good enough to render *something*, not metrically true.
- `depth_anything_v2` is NOT on PyPI — cloned + checkpoints downloaded in setup.sh.

### rerun (`pip install rerun-sdk>=0.16`)
```python
import rerun as rr
rr.init("exo2ego", spawn=True)
rr.set_time_sequence("frame", t)                       # shared timeline
rr.log("world/exo_video", rr.Image(rgb_hwc))           # image stream
rr.log("world/cloud", rr.Points3D(positions, colors=rgb_uint8, radii=r))
# camera frustum = Transform3D (c2w) + Pinhole at the same entity path:
rr.log("world/ego_cam",
       rr.Transform3D(translation=cam_center, mat3x3=R_c2w),   # camera-to-world
       rr.Pinhole(width=W, height=H, focal_length=[fx,fy],
                  principal_point=[cx,cy], camera_xyz=rr.ViewCoordinates.RDF))
rr.log("world/ego_cam/image", rr.Image(ego_rgb))       # drawn on the frustum plane
```
- Transform3D at a path = that entity's pose in world = **c2w** (NOT w2c). Convert.
- Our cameras are OpenCV RDF -> `camera_xyz=rr.ViewCoordinates.RDF`.

### diffusers SDXL-inpaint (`pip install diffusers accelerate`)
```python
from diffusers import AutoPipelineForInpainting
pipe = AutoPipelineForInpainting.from_pretrained(
    "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",   # dedicated inpaint model
    torch_dtype=torch.float16, variant="fp16").to("cuda")
out = pipe(prompt=..., image=rgb_pil, mask_image=mask_pil,
           num_inference_steps=25, strength=0.99, guidance_scale=7.5).images[0]
```
- Mask: **white(255)=inpaint, black(0)=keep** — matches our hole masks already.
- SDXL wants ~1024px; resize in/out. We still HARD-COMPOSITE in pixel space after,
  so only hole pixels ever change (the model can drift on kept regions otherwise).

### Coordinate convention (LOCKED)
All extrinsics/viewmats are **world-to-camera (w2c)**, OpenCV axes (+x right, +y down,
+z forward). Ego camera poses are authored as c2w then inverted to w2c for rendering.
ego_camera.py documents this at the top.

## Monocular Fallback Details
If single-camera or low parallax detected:
- Run Depth-Anything-V2 to estimate per-pixel depth.
- Unproject to point cloud using camera intrinsics from exo video (if available; else assume standard).
- Output same format as VGGT (point cloud + per-frame K, [R|t]).
- Ego placement uses same heuristic (action centroid + offset).
