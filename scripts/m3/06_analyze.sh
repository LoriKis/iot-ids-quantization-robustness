#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
PYTHON="${M3_PYTHON:-.venv/bin/python}"
RUN_DIR="${M3_RUN_DIR:-runs/milestone3}"
OUT_DIR="${M3_RESULTS_DIR:-reports/milestone3/results}"
PYTHONDONTWRITEBYTECODE=1 "$PYTHON" -B -m milestone3.analyze --config configs/m3/m3_config.json --run-dir "$RUN_DIR" --output "$OUT_DIR" "$@"
