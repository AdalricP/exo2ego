#!/usr/bin/env python3
"""
benchmark.py — quantify exo->ego synthesis against ground-truth ego video.

This is the Ego-Exo4D "Relations -> Translation -> Ego clip generation" evaluation:
we drive the virtual ego camera along the GROUND-TRUTH ego trajectory (--use-gt-ego),
render, and compare the predicted ego frames to the real ego video with the benchmark's
own metrics (PSNR, SSIM, LPIPS — see src/metrics.py).

PROTOCOL (full-frame): metrics over the whole frame. (The strict leaderboard variant
restricts to a GT object mask and forbids depth/point-cloud inputs; we use a
reconstructed point cloud + GT ego pose, so we report the pose-variant full-frame
numbers and say so. See docs/BENCHMARKING.md.)

Usage:
  # run the pipeline at GT ego poses, then score (needs a GT ego video + pose npz):
  python benchmark.py --input data/synth_exo.mp4 \
      --gt data/synth_ego.mp4 --gt-ego-pose data/synth_ego_pose.npz

  # score an already-rendered out/ego.mp4 without re-running the pipeline:
  python benchmark.py --skip-run --gt data/synth_ego.mp4

  # batch over an Ego-Exo4D manifest (one take per line: exo,ego,pose):
  python benchmark.py --manifest out/egoexo_takes.csv
"""
import os
import sys
import csv
import json
import time
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils import status_banner, print_status, logger
from src.metrics import score_sequence, read_video_rgb, resample_to, photometric_align


def _run_pipeline(args, out_dir):
    """Run Mode A with --use-gt-ego so predicted frames are at the TRUE ego viewpoint."""
    from run import build_parser, run_upload
    argv = ['--mode', 'upload', '--input', args.input,
            '--method', args.method, '--render-backend', args.render_backend,
            '--frames', str(args.frames), '--ego-frames', str(args.frames),
            '--stride', str(args.stride), '--output-dir', out_dir,
            '--no-spawn', '--use-gt-ego', '--gt', args.gt,
            '--gt-ego-pose', args.gt_ego_pose]
    if args.fill:
        argv.append('--fill')
    if args.use_provided_geometry:
        argv.append('--use-provided-geometry')
    if args.no_remote_autostart:
        argv.append('--no-remote-autostart')
    run_upload(build_parser().parse_args(argv))


def evaluate_one(input_video, gt_video, gt_pose, args, out_dir):
    """Run (unless --skip-run) + score one exo/ego pair. Returns a result dict."""
    one = argparse.Namespace(**vars(args))
    one.input, one.gt, one.gt_ego_pose = input_video, gt_video, gt_pose

    t0 = time.time()
    if not args.skip_run:
        if not gt_pose or not os.path.isfile(gt_pose):
            raise FileNotFoundError(
                f"--use-gt-ego needs an ego pose npz; got {gt_pose!r}. "
                "(synthetic: data/synth_ego_pose.npz; Ego-Exo4D: data.py writes one).")
        _run_pipeline(one, out_dir)
    run_dt = time.time() - t0

    pred_path = os.path.join(out_dir, 'ego.mp4')
    if not os.path.isfile(pred_path):
        raise FileNotFoundError(f"no predicted ego at {pred_path} (did the pipeline run?)")
    pred = read_video_rgb(pred_path)
    gt = read_video_rgb(gt_video)
    if not pred or not gt:
        raise RuntimeError(f"empty video(s): pred={len(pred)} gt={len(gt)}")
    gt = resample_to(gt, len(pred))   # temporal alignment to predicted count

    # optional: rectify the GT fisheye to the SAME linear pinhole K our renderer used, so
    # both sides share a camera model (Aria ego RGB is a strong fisheye). The fisheye calib
    # is stored in the ego pose npz by src/egoexo_geometry.
    if args.rectify_fisheye:
        from src.fisheye import FisheyeCalib, rectify_image
        d = np.load(gt_pose, allow_pickle=True)
        if 'fisheye_params' not in d:
            raise RuntimeError(f"{gt_pose} has no fisheye_params; rebuild it with "
                               "src.egoexo_geometry (needed for --rectify-fisheye).")
        nat = d['fisheye_native']
        cal = FisheyeCalib.from_params(d['fisheye_params'], int(nat[0]), int(nat[1]))
        K_lin = d['intrinsics'][0]
        H, W = int(d['image_hw'][0]), int(d['image_hw'][1])
        gt = [rectify_image(f, cal, K_lin, (H, W)) for f in gt]

    # optional GT-valid mask: exclude the black fisheye surround (Aria RGB is a circular
    # fisheye) so the metric reflects the actually-imaged region, not the black corners.
    masks = None
    if args.mask_black:
        import cv2
        masks = []
        for f in gt:
            g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
            masks.append(g > args.black_thresh)

    # optional photometric (exposure/white-balance) alignment: the render carries the exo
    # camera's ISP tone, which differs from the GT ego sensor. Correcting a global gain+bias
    # on the valid region is standard for cross-camera NVS eval; we ALWAYS keep the raw
    # (unaligned) score too so nothing is hidden. See src.metrics.photometric_align.
    score = score_sequence(pred, gt, masks=masks, with_lpips=not args.no_lpips)
    aligned = None
    if args.align_photometric not in (None, 'none'):
        pred_a = photometric_align(pred, gt, masks=masks, mode=args.align_photometric)
        aligned = score_sequence(pred_a, gt, masks=masks, with_lpips=not args.no_lpips)

    # carry the observability verdict (Lean gate) into the report if present
    obsv = {}
    meta_path = os.path.join(out_dir, 'ingest_metadata.json')
    if os.path.isfile(meta_path):
        try:
            obsv = json.load(open(meta_path)).get('observability', {})
        except Exception:
            pass

    def _pack(s):
        return {
            'psnr': round(s.psnr, 3), 'psnr_std': round(s.psnr_std, 3),
            'ssim': round(s.ssim, 4), 'ssim_std': round(s.ssim_std, 4),
            'lpips': round(s.lpips, 4), 'lpips_std': round(s.lpips_std, 4),
        }

    return {
        'input': input_video, 'gt': gt_video, 'gt_pose': gt_pose,
        'method': args.method, 'render_backend': args.render_backend,
        'frames_scored': score.n_frames, 'pipeline_seconds': round(run_dt, 1),
        'align_photometric': args.align_photometric,
        'metrics': _pack(score),
        'metrics_aligned': (_pack(aligned) if aligned is not None else None),
        'observability': {k: obsv.get(k) for k in ('verdict', 'theorem', 'parallax_px',
                                                   'face_visible', 'scale_cue')},
        'per_frame': score.per_frame,
    }


def _write_reports(results, out_dir):
    bdir = os.path.join(out_dir, 'benchmark')
    os.makedirs(bdir, exist_ok=True)
    jpath = os.path.join(bdir, 'report.json')
    with open(jpath, 'w') as f:
        json.dump({'results': results,
                   'generated': time.strftime('%Y-%m-%d %H:%M:%S')}, f, indent=2)

    # markdown summary table
    lines = ['# exo2ego benchmark — ego clip generation (full-frame vs GT ego)', '',
             'Metrics match Ego-Exo4D Relations/Translation (PSNR, SSIM, LPIPS).',
             'Higher PSNR/SSIM = better; lower LPIPS = better. Driven by GT ego pose.',
             '', '| take | method | frames | PSNR↑ | SSIM↑ | LPIPS↓ | observability |',
             '|------|--------|-------:|------:|------:|-------:|---------------|']
    for r in results:
        m = r['metrics']
        take = os.path.basename(r['input'])
        ver = r['observability'].get('verdict', '?')
        lines.append(f"| {take} | {r['method']} (raw) | {r['frames_scored']} | "
                     f"{m['psnr']:.2f} | {m['ssim']:.3f} | {m['lpips']:.3f} | {ver} |")
        if r.get('metrics_aligned'):
            ma = r['metrics_aligned']
            lines.append(f"| {take} | {r['method']} ({r['align_photometric']}-aligned) | "
                         f"{r['frames_scored']} | {ma['psnr']:.2f} | {ma['ssim']:.3f} | "
                         f"{ma['lpips']:.3f} | {ver} |")
    if len(results) > 1:
        import numpy as np
        avg = {k: float(np.mean([r['metrics'][k] for r in results]))
               for k in ('psnr', 'ssim', 'lpips')}
        lines.append(f"| **mean** | | | **{avg['psnr']:.2f}** | **{avg['ssim']:.3f}** "
                     f"| **{avg['lpips']:.3f}** | |")
    lines += ['', '_Protocol: full-frame, pose-providing variant (we use a reconstructed '
              'point cloud, which the strict leaderboard forbids). See docs/BENCHMARKING.md._']
    mpath = os.path.join(bdir, 'report.md')
    with open(mpath, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return jpath, mpath


def main():
    ap = argparse.ArgumentParser(description="exo->ego synthesis benchmark (Ego-Exo4D metrics)")
    ap.add_argument('--input', default='data/synth_exo.mp4', help='exo video')
    ap.add_argument('--gt', default='data/synth_ego.mp4', help='ground-truth ego video')
    ap.add_argument('--gt-ego-pose', default='data/synth_ego_pose.npz',
                    help='GT ego pose npz (extrinsics w2c, intrinsics, image_hw)')
    ap.add_argument('--manifest', default=None,
                    help='CSV with rows: exo_video,ego_video,ego_pose_npz (batch eval)')
    ap.add_argument('--method', default='monocular', choices=['auto', 'vggt', 'monocular'])
    ap.add_argument('--render-backend', default='cpu', choices=['auto', 'gsplat', 'cpu'])
    ap.add_argument('--frames', type=int, default=24)
    ap.add_argument('--stride', type=int, default=4)
    ap.add_argument('--fill', action='store_true')
    ap.add_argument('--use-provided-geometry', action='store_true')
    ap.add_argument('--no-remote-autostart', action='store_true')
    ap.add_argument('--no-lpips', action='store_true', help='skip LPIPS (no weights download)')
    ap.add_argument('--mask-black', action='store_true',
                    help='score only where GT is non-black (excludes fisheye surround; '
                         'use for Aria/Ego-Exo4D ego video)')
    ap.add_argument('--black-thresh', type=int, default=12,
                    help='luminance below this in GT counts as invalid (with --mask-black)')
    ap.add_argument('--align-photometric', default='none',
                    choices=['none', 'global', 'per-frame'],
                    help="correct a global exposure/white-balance mismatch vs the GT ego "
                         "sensor before scoring (render carries the exo ISP tone). 'global' "
                         "= one fixed correction for the clip (conservative); the raw score "
                         "is always reported alongside. See src/metrics.photometric_align.")
    ap.add_argument('--rectify-fisheye', action='store_true',
                    help='undistort the GT fisheye ego video to the pinhole K in the pose '
                         'npz (Ego-Exo4D/Aria); fair vs our pinhole render. See src/fisheye.py')
    ap.add_argument('--skip-run', action='store_true',
                    help='score existing out/ego.mp4, do not re-run the pipeline')
    ap.add_argument('--output-dir', default='out')
    args = ap.parse_args()

    status_banner('BENCHMARK', 'exo->ego ego clip generation (Ego-Exo4D metrics)')

    pairs = []
    if args.manifest:
        with open(args.manifest) as f:
            for row in csv.reader(f):
                if not row or row[0].strip().startswith('#'):
                    continue
                exo = row[0].strip()
                ego = row[1].strip() if len(row) > 1 else ''
                pose = row[2].strip() if len(row) > 2 else ''
                pairs.append((exo, ego, pose))
    else:
        pairs.append((args.input, args.gt, args.gt_ego_pose))

    results = []
    for i, (exo, ego, pose) in enumerate(pairs):
        # each take gets its own out subdir in batch mode so renders don't clobber
        out_dir = (os.path.join(args.output_dir, f'take_{i:02d}')
                   if len(pairs) > 1 else args.output_dir)
        os.makedirs(out_dir, exist_ok=True)
        try:
            print_status(f'[{i+1}/{len(pairs)}] take', os.path.basename(exo))
            res = evaluate_one(exo, ego, pose, args, out_dir)
            results.append(res)
            m = res['metrics']
            print_status('  PSNR / SSIM / LPIPS (raw)',
                         f"{m['psnr']:.2f} dB / {m['ssim']:.3f} / {m['lpips']:.3f}")
            if res.get('metrics_aligned'):
                ma = res['metrics_aligned']
                print_status(f"  PSNR / SSIM / LPIPS ({res['align_photometric']}-aligned)",
                             f"{ma['psnr']:.2f} dB / {ma['ssim']:.3f} / {ma['lpips']:.3f}")
        except Exception as e:
            logger.error(f"take {exo} failed: {e}")

    if not results:
        logger.error("no takes scored.")
        sys.exit(1)

    jpath, mpath = _write_reports(results, args.output_dir)
    status_banner('RESULTS', f'{len(results)} take(s) scored')
    print(open(mpath).read())
    print_status('JSON report', jpath)
    print_status('Markdown report', mpath)


if __name__ == '__main__':
    main()
