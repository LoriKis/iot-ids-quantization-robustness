#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
PYTHON="${M3_PYTHON:-.venv/bin/python}"
RUN_DIR="${M3_RUN_DIR:-runs/milestone3}"
WORKERS="${M3_WORKERS:-4}"
THREADS="${M3_THREADS:-2}"
PYTHONDONTWRITEBYTECODE=1 "$PYTHON" -B -m milestone3.runner train --config configs/m3/m3_config.json --run-dir "$RUN_DIR" --workers "$WORKERS" --threads "$THREADS" "$@"
