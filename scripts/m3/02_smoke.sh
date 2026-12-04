#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
PYTHON="${M3_PYTHON:-.venv/bin/python}"
RUN_DIR="${M3_SMOKE_DIR:-runs/milestone3-smoke}"
PYTHONDONTWRITEBYTECODE=1 "$PYTHON" -B -m milestone3.runner smoke --config configs/m3/m3_config.json --run-dir "$RUN_DIR" "$@"
