#!/usr/bin/env python3
"""
exo2ego — proper app front-end (Gradio web UI).

Launch it ONCE and leave it open; upload videos and run from the browser:
    ./gui                 (or)   .venv/bin/python app.py
then open http://127.0.0.1:7860

It wraps the same pipeline as run.py (no forked logic):
  - Upload tab: pick an exo video, set options, Run -> shows the ego video + the
    holes-overlay video + the stage log, and a button to pop the 3D scene (rerun).
  - Live tab: pick a source -> launches live mode, which opens its own rerun window
    and streams exo + ego + 3D as it processes a rolling buffer.

Note: the 3D scene uses the rerun *viewer* (a native window). The web page shows the
rendered ego video inline; "Open 3D scene" launches the rerun viewer on out/session.rrd.
"""
import os
import io
import sys
import contextlib
import subprocess

import gradio as gr

# Work around a known gradio_client 4.44 bug on Python 3.9: its JSON-schema -> type
# converter chokes on boolean schemas (`additionalProperties: true/false`) with
# "argument of type 'bool' is not iterable", crashing launch(). Treat bools as Any.
try:
    import gradio_client.utils as _gcu
    _orig_j2p = _gcu._json_schema_to_python_type

    def _safe_j2p(schema, defs=None):
        if isinstance(schema, bool):
            return "Any"
        return _orig_j2p(schema, defs)
    _gcu._json_schema_to_python_type = _safe_j2p

    _orig_get_type = _gcu.get_type

    def _safe_get_type(schema):
        if isinstance(schema, bool):
            return "Any"
        return _orig_get_type(schema)
    _gcu.get_type = _safe_get_type
except Exception:
    pass

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from run import build_parser, run_upload  # reuse the real pipeline
from src.remote import remote_health, remote_config  # RunPod offload status

OUT = os.path.join(ROOT, 'out')
VENV_PY = os.path.join(ROOT, '.venv', 'bin', 'python')
RERUN = os.path.join(ROOT, '.venv', 'bin', 'rerun')
PY = VENV_PY if os.path.exists(VENV_PY) else sys.executable


def pod_status_md(autostart=False):
    """One-line RunPod status for the GUI header.

    If a RunPod API key is in the environment, `autostart` will resume your pod and
    wait for its compute server before reporting. Otherwise it just reflects whatever
    EXO2EGO_REMOTE_URL / remote.json points at (the connect-to-running path)."""
    if autostart:
        from src.runpod_api import ensure_pod
        msg = ensure_pod()        # no-op + None if no API key; sets EXO2EGO_REMOTE_URL
        if msg:
            return "**" + msg.replace("RunPod:", "RunPod:**", 1)
    url, _ = remote_config()
    if not url:
        return ("**RunPod:** ⚪ not configured — running locally (monocular + CPU). "
                "Set `EXO2EGO_REMOTE_URL` to a running pod for VGGT + gsplat.")
    h = remote_health()
    if not h:
        return f"**RunPod:** 🔴 unreachable at `{url}` — falling back to local (monocular + CPU)."
    if not h.get('cuda'):
        return (f"**RunPod:** 🟡 reachable at `{url}` but reports **no CUDA** — staying "
                "local (monocular + CPU). Is this a GPU pod?")
    caps = [c for c in ('vggt', 'gsplat') if h.get(c)]
    gpu = h.get('gpu') or 'GPU'
    return (f"**RunPod:** 🟢 connected — `{gpu}` · {', '.join(caps) or 'no compute caps'} "
            f"available. `auto` will offload VGGT + gsplat here.")


def _gt_pair_for(video):
    """If a sibling ground-truth ego video + pose exist (synthetic pairs), return them
    so we can render ego-PREDICTED at the TRUE ego viewpoint and compare."""
    base = os.path.splitext(video)[0].replace('_exo', '')
    gt, pose = base + '_ego.mp4', base + '_ego_pose.npz'
    if os.path.isfile(gt) and os.path.isfile(pose):
        return gt, pose
    return None, None


def run_upload_app(video, method, backend, frames, stride, fill):
    if not video:
        return None, None, None, "⚠️  Upload an exo video first."
    argv = ['--mode', 'upload', '--input', video, '--method', method,
            '--render-backend', backend, '--frames', str(int(frames)),
            '--ego-frames', str(int(frames)), '--stride', str(int(stride)),
            '--no-spawn', '--rrd']
    if fill:
        argv.append('--fill')
    gt, pose = _gt_pair_for(video)
    if gt:
        argv += ['--gt', gt, '--use-gt-ego', '--gt-ego-pose', pose]
    args = build_parser().parse_args(argv)

    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            run_upload(args)
    except Exception as e:
        return None, None, None, buf.getvalue() + f"\n❌ ERROR: {e}"

    ego = os.path.join(OUT, 'ego.mp4')
    comp = os.path.join(OUT, 'comparison.mp4')
    note = ("\n✅ Done. Comparison shows EXO | EGO-PREDICTED | EGO-TRUE."
            if gt else "\n✅ Done (no ground-truth ego for this input, so EGO-TRUE is blank).")
    log = buf.getvalue() + note
    return (ego if os.path.exists(ego) else None,
            comp if os.path.exists(comp) else None,
            os.path.join(OUT, 'ego_raw.mp4'), log)


def run_synth_demo():
    """One click: build a synthetic exo+ego pair (known ego pose) and run exo->ego."""
    import subprocess
    exo = os.path.join(ROOT, 'data', 'synth_exo.mp4')
    if not os.path.isfile(exo):
        subprocess.run([PY, os.path.join(ROOT, 'tests', 'make_synthetic.py'),
                        '--out', exo, '--frames', '30'], cwd=ROOT)
    return run_upload_app(exo, 'monocular', 'cpu', 16, 2, False)


def open_3d_scene():
    rrd = os.path.join(OUT, 'session.rrd')
    if not os.path.exists(rrd):
        return "No recording yet — run the Upload tab first."
    exe = RERUN if os.path.exists(RERUN) else 'rerun'
    try:
        subprocess.Popen([exe, rrd])
        return "🟢 Opened the 3D scene in a rerun viewer window."
    except Exception as e:
        return f"Could not launch rerun ({e}). Try: {exe} {rrd}"


def start_live(source):
    if not source:
        return "⚠️  Provide a source (upload a file or type a path / webcam index)."
    try:
        subprocess.Popen([PY, os.path.join(ROOT, 'run.py'), '--mode', 'live',
                          '--source', source, '--loop-source'])
        return "🟢 Live mode launched — a rerun window will open and stream exo + ego + 3D."
    except Exception as e:
        return f"Could not start live mode: {e}"


def build_ui():
    with gr.Blocks(title="exo2ego", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# exo2ego\nThird-person video → first-person video through a live 3D scene.")

        with gr.Row():
            pod_md = gr.Markdown(pod_status_md())   # autostart already ran in __main__
            pod_refresh = gr.Button("↻ Refresh / wake pod", scale=0)
        pod_refresh.click(lambda: pod_status_md(autostart=True), None, pod_md)

        with gr.Tab("Upload"):
            with gr.Row():
                with gr.Column(scale=1):
                    in_video = gr.Video(label="Exo (third-person) video")
                    method = gr.Dropdown(["auto", "monocular", "vggt"], value="auto",
                                         label="Reconstruction")
                    backend = gr.Dropdown(["auto", "cpu", "gsplat"], value="auto",
                                          label="Render backend")
                    frames = gr.Slider(8, 48, value=16, step=1, label="Frames")
                    stride = gr.Slider(1, 12, value=3, step=1, label="Frame stride")
                    fill = gr.Checkbox(value=False, label="Generative gap-fill (SDXL; slow without CUDA)")
                    run_btn = gr.Button("Run", variant="primary")
                    demo_btn = gr.Button("▶ Synthetic exo→ego demo (with ground-truth)")
                with gr.Column(scale=1):
                    out_compare = gr.Video(label="EXO | EGO-PREDICTED | EGO-TRUE")
                    out_ego = gr.Video(label="Rendered ego (first-person)")
                    out_raw = gr.Video(label="Ego with holes (magenta = to fill)")
                    open_btn = gr.Button("Open 3D scene (rerun viewer)")
                    status = gr.Textbox(label="Status / stage log", lines=10, max_lines=10)
            run_btn.click(run_upload_app, [in_video, method, backend, frames, stride, fill],
                          [out_ego, out_compare, out_raw, status])
            demo_btn.click(run_synth_demo, None, [out_ego, out_compare, out_raw, status])
            open_btn.click(open_3d_scene, None, status)

        with gr.Tab("Live"):
            gr.Markdown("Replays a file as a fake live feed (or a webcam index / RTSP url). "
                        "Opens a rerun window that streams as it processes.")
            live_src = gr.Video(label="Live source video (file-as-live)")
            live_path = gr.Textbox(label="…or a path / webcam index / rtsp url",
                                   placeholder="data/synth_exo.mp4")
            live_btn = gr.Button("Start live", variant="primary")
            live_status = gr.Textbox(label="Status", lines=2)
            live_btn.click(lambda v, p: start_live(p or v), [live_src, live_path], live_status)

        gr.Markdown("_No local CUDA → monocular + CPU render unless a RunPod box is "
                    "connected (status above). With a pod up, `auto` offloads VGGT + "
                    "gsplat to it over HTTP; the rest of the pipeline stays local._")
    return demo


if __name__ == '__main__':
    host = os.environ.get('EXO2EGO_HOST', '127.0.0.1')  # 0.0.0.0 on a RunPod box
    # auto-resume the RunPod box if an API key is present (sets EXO2EGO_REMOTE_URL)
    print('[exo2ego] ' + pod_status_md(autostart=True).replace('**', '').replace('`', ''))
    build_ui().launch(server_name=host, server_port=7860, inbrowser=(host == '127.0.0.1'))
