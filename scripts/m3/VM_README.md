# Milestone 3 VM Execution Guide

Run these commands from the repository root on the Linux x86_64 VM (`torch 2.5.1+cpu` with `fbgemm`).

## 1. Environment Check & Preflight

Make sure `.venv` (or set `M3_PYTHON=/path/to/python3.11`) has Python 3.11 and the pinned packages (`torch`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `psutil`, `pytest`), and that `upstream/PAVE_artifact/data/balanced_CICIoT.csv` is present.

```bash
bash scripts/m3/01_preflight.sh
```

Run the unit tests and bounded smoke test (does not touch the test partition):

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m pytest -q tests/m3
bash scripts/m3/02_smoke.sh
```

## 2. Phase 1 — Validation Tuning (Seed 1, Train + Validation Only)

Tunes AT adversarial loss weight (`{0.3, 0.5}`) and QAT fine-tuning hyperparameters (`epochs in {3, 5}`, `lr in {1e-4, 5e-5}`) strictly on the validation set, and writes `runs/milestone3/selected_hyperparams.json`.

```bash
nohup bash scripts/m3/03_tune_validation.sh > m3_tune.log 2>&1 &
```

Wait for `m3_tune.log` to finish and inspect `runs/milestone3/tuning_summary.json` and `runs/milestone3/selected_hyperparams.json`.

## 3. Phase 2 — 4-Seed Training, Layer-Wise PTQ, and QAT (`[1, 7, 13, 29]`)

Trains and converts all 16 controlled variants across all 4 seeds using 4 parallel workers × 2 CPU threads (`8` cores total). Resumes cleanly per seed/model if interrupted.

```bash
nohup bash scripts/m3/04_train_and_quantize.sh > m3_train.log 2>&1 &
```

## 4. Phase 3 — Freeze & Single Final Test Evaluation

Freezes all model checkpoints and selected hyperparameters into `runs/milestone3/freeze.json`, verifies its SHA-256, then evaluates all 16 models × 4 seeds on the reserved 3,764-row test set (clean, FGSM, PGD-10, fake-quant surrogate, PGD-20 check, full transferability matrix, and single-thread CPU efficiency).

```bash
nohup bash scripts/m3/05_freeze_and_test.sh > m3_test.log 2>&1 &
```

## 5. Aggregate Metrics, Class-Wise Error Analysis & Figures

```bash
bash scripts/m3/06_analyze.sh
```

Outputs will be written to `reports/milestone3/results/`:
- `summary_metrics.csv` (mean ± sample SD across 4 seeds)
- `paired_deltas.csv` (paired per-seed differences)
- `transfer_summary.csv` (cross-model transferability matrix)
- `efficiency_summary.csv` (size, latency, throughput, VmHWM memory)
- `classwise_summary.csv` and `category_summary.csv` (27-class error analysis)
- `figures/*.png`

Copy `runs/milestone3/tuning_summary.json`, `runs/milestone3/selected_hyperparams.json`, `runs/milestone3/freeze.json`, `runs/milestone3/preflight.json`, `runs/milestone3/efficiency/`, `runs/milestone3/seeds/s*/test_eval/`, and `reports/milestone3/results/` back to your local machine to finalize the Milestone 3 report.
