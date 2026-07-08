#!/usr/bin/env bash
# =============================================================================
# exo2ego — pod-side launcher for the compute server (VGGT + gsplat over HTTP).
# Set this as your RunPod pod's *start command* (or run it once over SSH) so that
# auto-resume from the Mac (src/runpod_api.py) finds the server already listening:
#
#     bash /workspace/exo2ego/runpod_serve.sh
#
# It (re)installs deps if the ephemeral container disk was wiped on resume, then
# serves remote_server.py on 0.0.0.0:${EXO2EGO_REMOTE_PORT:-8000} (expose that port).
# Idempotent.
# =============================================================================
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PORT="${EXO2EGO_REMOTE_PORT:-8000}"

# A stop/resume wipes container-disk pip installs (RunPod ephemeral disk). If the
# deps aren't importable, re-run the bootstrap (fast when the volume cached wheels).
if ! python -c "import fastapi, uvicorn, gsplat" >/dev/null 2>&1; then
  echo "==> deps missing (resumed pod?) — running runpod_bootstrap.sh"
  bash "$ROOT/runpod_bootstrap.sh"
fi

echo "==> serving exo2ego compute on 0.0.0.0:${PORT}"
exec env EXO2EGO_REMOTE_PORT="$PORT" python remote_server.py
