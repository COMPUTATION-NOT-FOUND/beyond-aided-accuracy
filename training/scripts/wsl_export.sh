#!/bin/bash
# Export one training run to LiteRT inside Ubuntu on WSL, D-018. Called by build_model.sh.
# Arguments are Linux paths: run directory, output tflite, then optional names CSV.
set -euo pipefail
export PATH="/root/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export UV_PROJECT_ENVIRONMENT=/root/roshni-venv
export UV_LINK_MODE=copy
RUN="$1"
OUT="$2"
NAMES="${3:-}"
cd /mnt/d/Code/HCI/training
uv sync -q --group train --group export
ARGS=(export "$RUN" --out "$OUT" --calibration "$RUN/calibration.json")
if [ -n "$NAMES" ]; then
  ARGS+=(--names "$NAMES")
fi
uv run roshni-train "${ARGS[@]}"
