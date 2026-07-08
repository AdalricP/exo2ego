#!/usr/bin/env python3
"""
exo2ego orchestrator — wires all stages for both runtime modes.

  Mode A (upload):  python run.py --mode upload --input data/exo.mp4
                    ingest -> reconstruct -> ego_camera -> render -> [fill] -> dashboard
                    writes out/ego.mp4 + opens the rerun dashboard.

  Mode B (live):    python run.py --mode live --source data/exo.mp4
                    same modules on a rolling frame buffer; streams exo+ego+3D into
                    rerun live. file-as-live replays a video as a fake live feed.
                    Low FPS is fine.

Flags: --mode --input --source --stride --frames --fill --no-spawn
       --use-provided-geometry --use-gt-ego --method --render-backend
Each stage prints a STATUS banner with timings and reads/writes intermediates in out/.
"""
import os
import sys
import time
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils import status_banner, print_status, sample_frames, ensure_dir, logger


def _timed(fn, *a, **k):
    t0 = time.time()
    out = fn(*a, **k)
    return out, time.time() - t0


def _final_video(frames_rgb, path, fps=12.0):
    """Write the canonical out/ego.mp4 (holes black if unfilled). H.264 for playback."""
    from src.utils import write_video
    write_video(frames_rgb, path, fps=fps)  # frames are RGB


def _sample_n(video_path, n):
    """Read a video and return n BGR frames sampled evenly (or [] if unreadable)."""
    import cv2
    if not video_path or not os.path.isfile(video_path):
        return []
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        return []
    idx = np.linspace(0, len(frames) - 1, n).astype(int)
    return [frames[i] for i in idx]


def _comparison_video(out_dir, ego_pred_rgb, exo_path, gt_path, fps=12.0, panel_h=288):
    """Write out/comparison.mp4 = [EXO | EGO-PREDICTED | EGO-TRUE] labeled panels.

    exo + gt videos are resampled to the ego-predicted frame count so the three stay
    in lockstep regardless of strides. EGO-TRUE is blank if no GT ego video is given.
    """
    import cv2
    from src.utils import write_video
    P = len(ego_pred_rgb)
    exo = _sample_n(exo_path, P)
    gt = _sample_n(gt_path, P)

    def fit(img_bgr, label):
        h, w = img_bgr.shape[:2]
        s = panel_h / h
        im = cv2.resize(img_bgr, (int(w * s), panel_h))
        cv2.rectangle(im, (0, 0), (len(label) * 13 + 10, 26), (0, 0, 0), -1)
        cv2.putText(im, label, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        return im

    panels = []
    for i in range(P):
        e = fit(exo[i], 'EXO') if exo else np.zeros((panel_h, panel_h, 3), np.uint8)
        p = fit(cv2.cvtColor(ego_pred_rgb[i], cv2.COLOR_RGB2BGR), 'EGO-PREDICTED')
        g = (fit(gt[i], 'EGO-TRUE') if gt
             else fit(np.zeros_like(ego_pred_rgb[i]), 'EGO-TRUE (none)'))
        H = panel_h
        row = np.hstack([e, p, g])
        panels.append(row)
    path = os.path.join(out_dir, 'comparison.mp4')
    write_video(panels, path, fps=fps, is_bgr=True)
    return path


# =============================================================================
# Mode A — upload
# =============================================================================
def run_upload(args):
    from src.ingest import ingest
    from src.reconstruct import reconstruct
    from src.ego_camera import ego_path
    from src.render_ego import render_ego
    from src.fill import fill_frames
    from src.dashboard import run_dashboard
    import cv2

    timings = {}
    out_dir = args.output_dir
    ensure_dir(out_dir)

    # --- ingest ---
    (meta, frames), dt = _timed(ingest, args.input, out_dir, args.stride, args.frames)
    timings['ingest'] = dt

    # observability gate (Lean: proofs/Exo2Ego/Identifiability.lean)
    obsv = meta.get('observability', {})
    if obsv.get('verdict') == 'impossible' and args.require_observable:
        logger.error(f"Clip cannot yield a faithful ego view (Lean: {obsv.get('theorem')}). "
                     f"Reasons: {'; '.join(obsv.get('reasons', []))}. "
                     "Refusing (--require-observable). Use a clip with parallax + a visible "
                     "face, or drop the flag to render a best-effort guess anyway.")
        sys.exit(2)
    frame_paths = [os.path.join(out_dir, 'frames', f'frame_{i:06d}.png')
                   for i in range(len(frames))]

    # --- reconstruct ---
    recon, dt = _timed(reconstruct, frames, frame_paths, out_dir, args.method,
                       None, args.use_provided_geometry)
    timings['reconstruct'] = dt

    # --- ego camera ---
    path, dt = _timed(ego_path, recon.points, recon.image_hw, 'heuristic',
                      args.frames if args.ego_frames is None else args.ego_frames,
                      args.use_gt_ego, out_dir, exo_extrinsics=recon.cam_extrinsics,
                      gt_ego_pose=args.gt_ego_pose)
    timings['ego_camera'] = dt

    # --- render ---
    render, dt = _timed(render_ego, recon.points, recon.colors, path.extrinsics,
                        path.intrinsics, path.image_hw, out_dir, args.render_backend)
    timings['render'] = dt

    # --- fill (toggleable) ---
    filled, dt = _timed(fill_frames, render.rgb, render.masks, args.fill,
                        output_dir=out_dir)
    timings['fill'] = dt

    # canonical output
    _final_video(filled, os.path.join(out_dir, 'ego.mp4'))
    print_status('Final ego video', os.path.join(out_dir, 'ego.mp4'))

    # triptych: exo | ego-predicted | ego-true
    gt_path = args.gt if (args.gt and os.path.isfile(args.gt)) else None
    cmp_path = _comparison_video(out_dir, filled, args.input, gt_path)
    print_status('Comparison (exo|pred|true)', cmp_path)

    # --- dashboard ---
    gt_frames = None
    if os.path.isfile(args.gt) if args.gt else False:
        gt_frames = sample_frames(args.gt, stride=args.stride, max_frames=len(frames))
    # show filled frames in the dashboard ego stream
    render.rgb = filled
    rrd = os.path.join(out_dir, 'session.rrd') if args.rrd else None
    _timed(run_dashboard, recon, path, render, frames, gt_frames,
           "exo2ego", not args.no_spawn, rrd)

    _print_summary(timings, args)


# =============================================================================
# Mode B — live (rolling buffer; file-as-live / webcam / rtsp)
# =============================================================================
def run_live(args):
    from src.reconstruct import reconstruct
    from src.ego_camera import ego_path
    from src.render_ego import render_ego
    from src.dashboard import init_dashboard, log_scene, log_frame
    import cv2

    status_banner('LIVE', f'source={args.source}, update_every={args.update_every}')
    cap = _open_source(args.source)
    if cap is None:
        logger.error(f"Could not open live source: {args.source}")
        return

    rr = init_dashboard("exo2ego-live", spawn=not args.no_spawn, degraded=True)
    buffer = []
    t = 0
    updates = 0
    backend = args.render_backend

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                if args.loop_source and isinstance(args.source, str) and os.path.isfile(args.source):
                    cap.release(); cap = _open_source(args.source); continue
                break

            # downsample for speed
            frame = _resize_long(frame, args.live_res)
            buffer.append(frame)
            if len(buffer) > args.buffer:
                buffer.pop(0)

            # periodic scene update on the rolling buffer
            if t % args.update_every == 0 and len(buffer) >= 1:
                try:
                    recon = reconstruct(buffer, None, args.output_dir, 'monocular',
                                        None, False, save=False)
                    path = ego_path(recon.points, recon.image_hw, 'heuristic',
                                    num_frames=1, use_gt_ego=False,
                                    exo_extrinsics=recon.cam_extrinsics)
                    render = render_ego(recon.points, recon.colors, path.extrinsics,
                                        path.intrinsics, path.image_hw,
                                        args.output_dir, backend, save=False)
                    ext = recon.points.max(0) - recon.points.min(0)
                    radius = float(np.max(ext)) * 0.0015 + 1e-4
                    log_scene(rr, recon.points, recon.colors, recon.cam_extrinsics,
                              recon.cam_intrinsics, recon.image_hw, point_radius=radius)
                    log_frame(rr, t, exo_frame=frame[..., ::-1], ego_rgb=render.rgb[0],
                              ego_mask=render.masks[0], ego_w2c=path.extrinsics[0],
                              ego_K=path.intrinsics[0], ego_hw=path.image_hw)
                    updates += 1
                    print_status(f'live update {updates}', f'frame {t}, '
                                 f'{len(recon.points):,} pts')
                except Exception as e:
                    logger.warning(f"live update at t={t} failed: {e}")
            else:
                # cheap: just stream the exo frame on the timeline between updates
                log_frame(rr, t, exo_frame=frame[..., ::-1])

            t += 1
            if args.max_live_frames and t >= args.max_live_frames:
                break
            time.sleep(max(0.0, 1.0 / args.live_fps))
    finally:
        cap.release()
    print_status('Live frames processed', f'{t}')
    print_status('Scene updates', f'{updates}')


# =============================================================================
# Helpers
# =============================================================================
def _open_source(source):
    import cv2
    if isinstance(source, str) and source.isdigit():
        source = int(source)            # webcam index
    cap = cv2.VideoCapture(source)
    return cap if cap.isOpened() else None


def _resize_long(img, long_side):
    import cv2
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    if s < 1.0:
        img = cv2.resize(img, (int(w * s), int(h * s)))
    return img


def _print_summary(timings, args):
    status_banner('SUMMARY', 'upload pipeline complete')
    for k, v in timings.items():
        print_status(k, f'{v:.1f}s')
    print_status('TOTAL', f'{sum(timings.values()):.1f}s')
    print_status('Fill', 'ON' if args.fill else 'OFF')
    print_status('Outputs', os.path.join(args.output_dir, 'ego.mp4')
                 + ', reconstruction.npz, point_cloud.ply')


def build_parser():
    p = argparse.ArgumentParser(description="exo2ego: third-person video -> first-person")
    p.add_argument('--mode', choices=['upload', 'live'], default='upload')
    p.add_argument('--input', default='data/exo.mp4', help='input video (upload mode)')
    p.add_argument('--source', default='data/exo.mp4',
                   help='live source: video file | webcam index | rtsp url')
    p.add_argument('--gt', default='data/ego.mp4', help='ground-truth ego (optional)')
    p.add_argument('--output-dir', default='out')
    p.add_argument('--stride', type=int, default=8, help='frame sampling stride')
    p.add_argument('--frames', type=int, default=24, help='max frames to ingest')
    p.add_argument('--ego-frames', type=int, default=None,
                   help='ego path length (defaults to --frames)')
    p.add_argument('--fill', action='store_true', help='enable SDXL-inpaint gap fill')
    p.add_argument('--method', default='auto', choices=['auto', 'vggt', 'monocular'])
    p.add_argument('--render-backend', default='auto', choices=['auto', 'gsplat', 'cpu'])
    p.add_argument('--use-provided-geometry', action='store_true',
                   help='load Ego-Exo4D poses+cloud (license pending; stub)')
    p.add_argument('--use-gt-ego', action='store_true',
                   help='render from a known ego pose file (for predicted-vs-true)')
    p.add_argument('--gt-ego-pose', default=None,
                   help='ego pose npz (from make_synthetic, or Ego-Exo4D later)')
    p.add_argument('--no-spawn', action='store_true', help='do not open rerun viewer')
    p.add_argument('--no-remote-autostart', action='store_true',
                   help='do not auto-resume a RunPod box even if RUNPOD_API_KEY is set')
    p.add_argument('--require-observable', action='store_true',
                   help='abort if the clip cannot yield a faithful ego view '
                        '(no parallax / no face / no scale — see proofs/Exo2Ego)')
    p.add_argument('--rrd', action='store_true',
                   help='also write out/session.rrd (open later: rerun out/session.rrd)')
    # live tuning
    p.add_argument('--update-every', type=int, default=5)
    p.add_argument('--buffer', type=int, default=8)
    p.add_argument('--live-res', type=int, default=384)
    p.add_argument('--live-fps', type=float, default=6.0)
    p.add_argument('--max-live-frames', type=int, default=120)
    p.add_argument('--loop-source', action='store_true')
    return p


def main():
    args = build_parser().parse_args()
    status_banner('EXO2EGO', f'mode={args.mode}')
    # auto-resume a RunPod box if RUNPOD_API_KEY is set (sets EXO2EGO_REMOTE_URL so the
    # CUDA-only stages offload). No-ops without a key; --no-remote-autostart skips it.
    if not args.no_remote_autostart:
        try:
            from src.runpod_api import ensure_pod
            msg = ensure_pod()
            if msg:
                print_status('RunPod', msg.replace('RunPod: ', ''))
        except Exception as e:
            logger.warning(f"RunPod auto-start skipped: {e}")
    if args.mode == 'upload':
        if not os.path.isfile(args.input):
            logger.error(f"Input video not found: {args.input}. Place your exo video "
                         "there or pass --input.")
            sys.exit(1)
        run_upload(args)
    else:
        run_live(args)


if __name__ == '__main__':
    main()
