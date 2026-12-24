#!/bin/bash
# Downloads the public sets into the dataset root, D-035 and D-039. Run from Git Bash.
# Needs the lead's own Kaggle token in ~/.kaggle/kaggle.json, never in the repository.
# Over 1 GB, accepted 2026-10-02. Licences are in docs/LICENSES.md before any download.
set -euo pipefail
ROOT="${ROSHNI_DATA:-/d/RoshniData}"
mkdir -p "$ROOT/public"
cd "$(dirname "$0")/.."
uv run --group train kaggle datasets download -d humansintheloop/dollar-street-dataset \
  -p "$ROOT/public/dollar_street" --unzip
echo "done, next: roshni-train intake folders, then manifest group"
