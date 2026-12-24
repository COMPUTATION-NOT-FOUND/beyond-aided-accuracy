#!/bin/bash
# One model from a manifest to the app's assets. Run from Git Bash on the GPU machine.
#
#   bash training/scripts/build_model.sh <notes|everyday|products> <manifest.csv> [train flags]
#
# Validates, trains on the GPU, calibrates, drafts Urdu names for everyday and products,
# exports under WSL and copies <name>.tflite and <name>.json into the app's assets, where
# the app finds them by name and checks the digest, D-031. Notes speak amounts, not names.
# ROSHNI_DATA is the dataset root, default /d/RoshniData. ASSETS overrides the target
# folder, which the dry run uses so a synthetic model never lands in the real app. RUNS
# overrides where runs are written. MIN_PER_CLASS, default 20, applies to every check.
set -euo pipefail
NAME="$1"
MANIFEST="$2"
shift 2
case "$NAME" in notes | everyday | products) ;; *) echo "name must be notes, everyday or products"; exit 1 ;; esac
ROOT="${ROSHNI_DATA:-/d/RoshniData}"
MIN="${MIN_PER_CLASS:-20}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
ASSETS="${ASSETS:-$REPO/app/src/main/assets}"
RUN="${RUNS:-$REPO/training/runs}/$NAME"
cd "$REPO/training"
mkdir -p "$(dirname "$RUN")"

to_linux() { echo "$1" | sed -E 's|^/([a-zA-Z])/|/mnt/\L\1/|'; }

echo "== validate"
uv run roshni-train manifest validate "$MANIFEST" --root "$ROOT" --min-per-class "$MIN"
uv run roshni-train manifest summary "$MANIFEST" > "$RUN.summary.json" 2> /dev/null || true

echo "== train"
uv run roshni-train train "$MANIFEST" --root "$ROOT" --out "$RUN" --min-per-class "$MIN" "$@"

echo "== calibrate"
uv run roshni-train calibrate "$RUN/logits.npz" --out "$RUN/calibration.json" || {
  echo "no threshold rejects enough unknowns, the model is not safe to ship, see $RUN/calibration.json"
  exit 1
}

NAMES_ARG=""
if [ "$NAME" != "notes" ]; then
  echo "== names"
  uv run roshni-train names "$MANIFEST" --out "tables/${NAME}_names.csv"
  NAMES_ARG="$(to_linux "$REPO/training/tables/${NAME}_names.csv")"
fi

echo "== export under WSL"
MSYS_NO_PATHCONV=1 wsl -u root -- bash "$(to_linux "$REPO/training/scripts/wsl_export.sh")" \
  "$(to_linux "$RUN")" "$(to_linux "$RUN/$NAME.tflite")" $NAMES_ARG

echo "== copy to $ASSETS"
mkdir -p "$ASSETS"
cp "$RUN/$NAME.tflite" "$ASSETS/$NAME.tflite"
cp "$RUN/$NAME.json" "$ASSETS/$NAME.json"
echo "done, $NAME is in the app's assets, build and install with scripts/install_app.sh"
