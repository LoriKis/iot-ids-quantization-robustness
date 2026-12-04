#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
PYTHON="${M3_PYTHON:-.venv/bin/python}"
RUN_DIR="${M3_RUN_DIR:-runs/milestone3}"
WORKERS="${M3_WORKERS:-4}"
THREADS="${M3_THREADS:-1}"

FREEZE_OUT="$(PYTHONDONTWRITEBYTECODE=1 "$PYTHON" -B -m milestone3.runner freeze --config configs/m3/m3_config.json --run-dir "$RUN_DIR")"
echo "$FREEZE_OUT"
CONFIRM_FREEZE="$(echo "$FREEZE_OUT" | awk -F= '/^CONFIRM_FREEZE=/{print $2}')"
if [[ -z "$CONFIRM_FREEZE" ]]; then
  echo "Failed to capture CONFIRM_FREEZE" >&2
  exit 2
fi

PYTHONDONTWRITEBYTECODE=1 "$PYTHON" -B -m milestone3.runner test-eval \
  --config configs/m3/m3_config.json \
  --run-dir "$RUN_DIR" \
  --confirm-freeze "$CONFIRM_FREEZE" \
  --workers "$WORKERS" \
  --threads "$THREADS" "$@"
