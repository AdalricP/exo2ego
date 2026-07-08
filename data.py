#!/usr/bin/env python3
"""
data.py — automate Ego-Exo4D acquisition (everything except the one license signature).

Flow (mirrors the project spec):
  1. Check for Ego-Exo4D access: the `ego4d` package + AWS credentials.
  2. If credentials are MISSING, print the ONE manual step (sign the license, paste
     the AWS keys) and HALT.
  3. Once credentials exist, download ONLY the chosen takes (not the whole dataset):
     metadata first, then per-take exo+ego video, poses/trajectory, point cloud.
  4. Zero-manual fallback: if creds are pending, the pipeline still runs on a local
     video (data/exo.mp4) — see run.py. This script just reports that and exits 0.

CLI (verified from facebookresearch/Ego4d ego4d/egoexo/download/README.md):
    pip install ego4d --upgrade
    egoexo -o <out> --parts metadata
    egoexo -o <out> --parts <parts...> --uids <uid...> --views ego exo
Part names vary by release, so we discover them at runtime via `egoexo --help`
instead of hardcoding a possibly-stale list.
"""
import os
import sys
import shutil
import argparse
import subprocess

EGOEXO_DIR = os.environ.get('EGOEXO_DIR', 'data/egoexo')

LICENSE_BLOCK = """
================================================================================
  ONE MANUAL STEP — Ego-Exo4D license (then this script does the rest)
================================================================================
  1. Open:  https://ego-exo4d-data.org/  ->  "Get the Data" / sign the license.
  2. You'll be emailed an AWS Access Key ID + Secret Access Key.
  3. Paste them into your shell (or run `aws configure`):

       export AWS_ACCESS_KEY_ID=<the key id>
       export AWS_SECRET_ACCESS_KEY=<the secret>

  4. Re-run:  python data.py --takes 2

  Until then, the pipeline runs on your local data/exo.mp4 — you are NOT blocked:
       python run.py --mode upload --input data/exo.mp4
================================================================================
"""


def have_ego4d_pkg() -> bool:
    return shutil.which('egoexo') is not None


def have_aws_credentials() -> bool:
    if os.environ.get('AWS_ACCESS_KEY_ID') and os.environ.get('AWS_SECRET_ACCESS_KEY'):
        return True
    cred_file = os.path.expanduser('~/.aws/credentials')
    return os.path.isfile(cred_file)


def discover_parts() -> list:
    """Ask the installed egoexo CLI which --parts it supports (avoids stale names)."""
    try:
        out = subprocess.run(['egoexo', '--help'], capture_output=True, text=True,
                             timeout=30)
        text = out.stdout + out.stderr
        # crude scan for the parts choices line
        wanted = ['metadata', 'takes', 'captures', 'take_trajectory', 'trajectory',
                  'point_cloud', 'annotations', 'take_vrs', 'ego_pose']
        found = [w for w in wanted if w in text]
        return found
    except Exception:
        return []


def run_egoexo(parts, uids=None, views=None, out=EGOEXO_DIR, dry_run=False):
    cmd = ['egoexo', '-o', out, '--parts'] + parts
    if uids:
        cmd += ['--uids'] + uids
    if views:
        cmd += ['--views'] + views
    print('  $ ' + ' '.join(cmd))
    if dry_run:
        return 0
    return subprocess.call(cmd)


def pick_default_takes(n: int) -> list:
    """Return [] -> caller downloads metadata and the user selects take UIDs.

    We avoid hardcoding take UIDs (they change across releases). After metadata is
    downloaded, list cooking/bike-repair takes from takes.json and pick the first n.
    """
    import json
    takes_json = os.path.join(EGOEXO_DIR, 'takes.json')
    if not os.path.isfile(takes_json):
        return []
    with open(takes_json) as f:
        takes = json.load(f)
    # prefer procedural tabletop tasks (cooking / bike repair) for good reconstruction
    def is_tabletop(t):
        s = (t.get('task_name', '') + t.get('parent_task_name', '')).lower()
        return any(k in s for k in ('cook', 'bike', 'repair', 'health'))
    chosen = [t for t in takes if is_tabletop(t)][:n]
    if len(chosen) < n:
        chosen += takes[:n - len(chosen)]
    return [t['take_uid'] for t in chosen]


def main():
    ap = argparse.ArgumentParser(description="Ego-Exo4D automated acquisition")
    ap.add_argument('--takes', type=int, default=2, help='number of takes for the MVP')
    ap.add_argument('--uids', nargs='*', default=None, help='explicit take UIDs')
    ap.add_argument('--out', default=EGOEXO_DIR)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    print("== Ego-Exo4D acquisition ==")

    # License is the long pole (~2 day approval) — surface it first if creds are absent.
    if not have_aws_credentials():
        print(LICENSE_BLOCK)
        if not have_ego4d_pkg():
            print("  (Also install the downloader while you wait: pip install ego4d --upgrade)")
        sys.exit(0)   # not an error — we're intentionally halting on the license step

    if not have_ego4d_pkg():
        print("  Credentials found, but the egoexo CLI is missing. Install it:")
        print("      pip install ego4d --upgrade")
        print("  (then re-run this script)")
        sys.exit(0)

    parts = discover_parts()
    print(f"  Supported parts detected: {parts or '(could not detect; using defaults)'}")

    # 1) metadata first (small) so we can pick takes
    print("\n-- downloading metadata --")
    run_egoexo(['metadata'], out=args.out, dry_run=args.dry_run)

    # 2) choose takes
    uids = args.uids or pick_default_takes(args.takes)
    if not uids:
        print("  Could not auto-pick take UIDs. Inspect data/egoexo/takes.json and "
              "re-run with --uids <uid1> <uid2>.")
        sys.exit(0)
    print(f"  Selected take UIDs: {uids}")

    # 3) download the chosen takes: video (ego+exo), trajectory/poses, point cloud
    dl_parts = [p for p in ['takes', 'captures', 'take_trajectory', 'trajectory',
                            'point_cloud', 'annotations'] if (not parts or p in parts)]
    print("\n-- downloading selected takes --")
    rc = run_egoexo(dl_parts, uids=uids, views=['ego', 'exo'], out=args.out,
                    dry_run=args.dry_run)

    if rc == 0:
        print("\n== done ==")
        print(f"  Data in: {args.out}")
        print("  Validate ego placement without VGGT using the provided geometry:")
        print("      python run.py --mode upload --use-provided-geometry --use-gt-ego")
    else:
        print(f"\n  egoexo exited with code {rc}. Check credentials / take UIDs.")


if __name__ == '__main__':
    main()
