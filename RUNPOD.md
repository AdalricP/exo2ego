# Running exo2ego on RunPod (real VGGT + gsplat)

This is the quality path: dense multi-view reconstruction (VGGT) + real Gaussian
splatting (gsplat), which the Mac can't do (no CUDA). ~15 min to a live scene.

## 1. Create the pod
On https://runpod.io → **Deploy** → **GPU Pod**:
- **GPU:** RTX 4090 (24 GB) is plenty. (A5000/A6000/L4 also fine.)
- **Template:** any **"RunPod PyTorch 2.x"** image (ships CUDA + torch already).
- **Disk:** 40 GB container + 20 GB volume (VGGT-1B weights + datasets).
- **Expose HTTP ports:** add **8080** (viser), **7860** (app), **8000** (compute API).
- Add your SSH public key (you have one at `~/.ssh/id_ed25519.pub`).

Deploy, then **Connect** → copy the SSH command (or use the web terminal).

## 2. Get the code + bootstrap
On the pod:
```bash
git clone <your exo2ego repo>  exo2ego   # or scp it up; see "Uploading" below
cd exo2ego
bash runpod_bootstrap.sh
```
The bootstrap verifies CUDA, installs deps (keeping the pod's CUDA torch), compiles
**gsplat**, clones **VGGT** + **Depth-Anything-V2**, and prints the run commands.
(gsplat compiling its CUDA extension takes a few minutes — that's normal.)

### Uploading the repo (if it's not on GitHub)
From your Mac:
```bash
# zip without the local venv / outputs, then scp to the pod
cd ~/Desktop && zip -r exo2ego.zip exo2ego -x 'exo2ego/.venv/*' 'exo2ego/out/*' \
    'exo2ego/third_party/*' 'exo2ego/checkpoints/*' 'exo2ego/data/*.mp4'
scp -P <PORT> exo2ego.zip root@<POD_IP>:/workspace/ && \
  ssh -p <PORT> root@<POD_IP> 'cd /workspace && unzip -q exo2ego.zip'
```

## 3. Reconstruct + view
```bash
# real multi-view scene from EgoExOR exo views (no license, ~tens of MB):
python data_egoexor.py --h5 miss_4.h5 --start 200 --num 24

# VGGT reconstruction (CUDA) + gsplat render:
python run.py --mode upload --input data/exo.mp4 --method vggt \
    --render-backend gsplat --no-spawn

# interactive scene + placeable camera (MUST bind 0.0.0.0 for the proxy):
EXO2EGO_HOST=0.0.0.0 python viewer.py --host 0.0.0.0 --port 8080 --backend gsplat
```
Open **https://<POD_ID>-8080.proxy.runpod.net** (the port-8080 proxy URL shown in the
RunPod dashboard). Fly around, drag the camera gizmo, render from any pose — now with
dense geometry + Gaussian splatting.

Web app instead: `EXO2EGO_HOST=0.0.0.0 python app.py` → the `-7860` proxy URL.

## 3b. OFFLOAD mode — GUI on your Mac, only VGGT + gsplat on the pod
You don't have to run the whole app on the pod. Keep the Gradio GUI (and ingest, ego
camera, fill, dashboard) on your Mac and offload *just* the two CUDA stages over HTTP.

**On the pod** — start the compute server (port 8000 must be exposed, see step 1):
```bash
EXO2EGO_REMOTE_PORT=8000 python remote_server.py     # binds 0.0.0.0:8000
# optional shared secret:  EXO2EGO_REMOTE_TOKEN=mysecret python remote_server.py
```
Check it: open `https://<POD_ID>-8000.proxy.runpod.net/health` → `{"cuda":true,...}`.

**On your Mac** — point the app at the pod and launch as usual:
```bash
export EXO2EGO_REMOTE_URL=https://<POD_ID>-8000.proxy.runpod.net
# export EXO2EGO_REMOTE_TOKEN=mysecret   # only if you set one on the pod
./gui                                    # header shows 🟢 connected + the GPU name
```
With the pod connected, `--method auto` / `--render-backend auto` (the GUI defaults)
route VGGT and gsplat to the pod automatically; the rest runs locally. A
`remote.json` (`{"url":"...","token":"..."}`) in the repo root works instead of the
env vars. If the pod is down/unset, everything silently falls back to monocular + CPU.

## 3c. AUTO-LAUNCH mode — GUI resumes the pod for you (RunPod API key)
If your RunPod API key is in your environment, the app will resume your pod on launch
and wire the compute URL automatically — no copy-pasting proxy URLs.

**One-time pod setup:** put the repo + deps on the persistent `/workspace` volume
(run `runpod_bootstrap.sh` once there). Either set the pod's **start command** to
`bash /workspace/exo2ego/runpod_serve.sh`, **or** just rely on the zero-touch SSH
auto-start below — on launch we SSH into the pod (route discovered from the RunPod
API; key `~/.ssh/id_ed25519`) and run `runpod_serve.sh` for you. Knobs:
`EXO2EGO_RUNPOD_SSH=0` disables it, `EXO2EGO_SSH_KEY` / `EXO2EGO_RUNPOD_REPO` override
the key path / repo path on the pod.

**On your Mac:**
```bash
export RUNPOD_API_KEY=...           # the only required var; EXO2EGO_RUNPOD_API_KEY also works
export RUNPOD_POD_ID=...            # optional if you have exactly one pod; else pick one
./gui                               # resumes the pod, waits for /health, then offloads
```
`python -m src.runpod_api` lists your pods + their derived URLs as a quick check. The
CLI (`run.py`) auto-resumes too; pass `--no-remote-autostart` to skip it.

> ⚠️ **Ephemeral disk:** a stop/resume wipes container-disk pip installs (incl. the
> gsplat CUDA build). Keep the repo + venv on the `/workspace` volume, or `runpod_serve.sh`
> will re-bootstrap on each resume (slow: gsplat recompiles). If you resume often, it's
> cheaper to just leave the pod running and use **3b** (`EXO2EGO_REMOTE_URL`).

## 4. Pull results back to your Mac
```bash
scp -P <PORT> root@<POD_IP>:/workspace/exo2ego/out/freecam.mp4 ~/Desktop/
```

## Notes / troubleshooting
- **gsplat build fails:** ensure the CUDA toolkit matches torch (`nvcc --version` vs
  `python -c "import torch;print(torch.version.cuda)"`). The PyTorch templates match by
  default. If it still fails, `pip install ninja` then retry `pip install gsplat`.
- **VGGT first run:** the inference call (`preds["pose_enc"]`, `pose_encoding_to_extri_intri`,
  `unproject_depth_map_to_point_map`) was written from VGGT's README but never executed
  on real CUDA — the output-dict keys may have drifted. If it errors, paste the traceback
  and I'll fix the call signature (it's isolated in `src/reconstruct.py::_reconstruct_vggt`).
  Until then, `--method monocular` always works as a fallback.
- **VGGT OOM:** lower `--frames` (e.g. 12) and `--stride`; VGGT-1B + many frames is
  heavy. 24 GB handles ~20–30 frames at 512px.
- **viser/app not reachable:** they must bind `0.0.0.0` (use `EXO2EGO_HOST=0.0.0.0`),
  and the port must be exposed in the pod config. Use the `*.proxy.runpod.net` URL.
- **rerun:** the native viewer needs a display; on a headless pod use `--rrd` and pull
  `out/session.rrd` to your Mac (`rerun out/session.rrd`), or skip rerun and use viser.
- **Stop the pod when idle** — GPU pods bill by the minute.
```
EXO2EGO_HOST=0.0.0.0 python app.py        # web app on :7860
./gui scene --host 0.0.0.0                 # viewer on :8080
```
