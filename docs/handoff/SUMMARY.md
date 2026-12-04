# Milestone 3 — compacted handoff (from antigravity session `ec693476`)

- Source transcript: `docs/handoff/antigravity-ec693476-transcript.jsonl` (212 steps, 2026-11-28 → 2026-12-01, read-only copy; original untouched at `~/.gemini/antigravity/...`)
- Compact by: 2026-12-03 (this session). Provenance and details in `README.md`.
- Status: code complete and unit-tested; campaign **in progress** (tune crashed once, fix applied — see "Where it stopped").

## Goal (from Moodle, Milestone 3 – Contribute)
Investigate why/where quantization affects Transformer robustness.

- **Research question (main):** How do post-training quantization, QAT, and adversarial training interact in Transformer-based IoT intrusion detection, and what robustness–efficiency trade-off do they produce under adversarial attacks?
  - Sub-question: which parts of the Transformer can be quantized without significantly reducing adversarial robustness?
- Required experiments: layer-wise quantization ablation (classifier / FFN / attention / all-linear), adversarial transferability between models (FP32→INT8, INT8→FP32, adversarial training), robustness–efficiency trade-off (clean acc / adversarial robustness / size / memory / inference speed), class-wise error analysis, **≥4 random seeds** (mean ± SD), test set only for final evaluation.
- Test set is reserved for final evaluation only; all tuning is validation-only. Use the exact same M2 group-disjoint split for all FP32/INT8/QAT/AT comparisons.

## Setup (verified by preflight, 2026-12-01)
- Machine (this Mac): Apple M4, 10 cores, 16 GB RAM, 277.77 GB free, torch 2.14.1, `qnnpack` INT8 only (no fbgemm on ARM64 macOS — local fallback is for local runs only), MPS available and used for FP32 base training (`execution.train_device: mps`).
- Split (M2, `split_v2`): train 22,412 / validation 3,821 / test 3,764 (group-disjoint).
- Model: PAVE Standard Transformer, input 39 features, d_model 96, 4 heads, 3 layers, d_ff 384, 27 classes, repeated-row 50-step sequences, dropout 0.1 (~352k params).
- Seeds: [1, 7, 13, 29] (same as M1/M2). **FP32-Ord seed-1 already trained** (best_epoch 20, val score 0.5757, 155.4s wall).
- Config: `configs/m3/m3_config.json` (16 model arms: FP32-Ord, PTQ-Ord-{Classifier,FFN,Attention,All}, FP32-Ord-FT, PTQ-Ord-FT, QAT-Ord, FP32-AT, PTQ-AT-{Classifier,FFN,Attention,All}, FP32-AT-FT, PTQ-AT-FT, AT-QAT).
- Training: 25 epochs, batch 512, lr 1e-3, wd 1e-4, adversarial = clean_weight 0.5 + adv_weight 0.5 default (AT sweep {0.3, 0.5}).
- Quantization: static PTQ + QAT, backend qnnpack, calibration per-class 20 rows, scopes classifier/ffn/attention/all_linear (2/6/12/23 linear layers).
- Tuning is seed-1-validation-only: AT sweep at_adv_weights [0.3, 0.5]; QAT grid epochs [3, 5] × lr [1e-4, 5e-5] (both ord and AT-QAT). Selected → `selected_hyperparams.json`.
- Evaluation after freeze: FGSM + PGD-10 (eps 0.05/0.1) on all 16 models; int8 models via BPDA (grad=int8-forward / target=int8) with exact-forward verification; fake-quant surrogate attacks; zero-query transfer matrix; PGD-20x3 check (core models); efficiency suite (13 models, seed 1); 27-class error analysis; multi-seed mean ± SD (ddof=1).

## Where the previous (antigravity) session stopped
1. Preflight **PASS** with the exact JSON in `runs/milestone3/preflight.json`.
2. **Tests: 7/7 pass** (`tests/m3/test_milestone3.py`).
3. Local-machine experiment (VM plan cancelled) was started 2026-12-01. FP32-Ord seed-1 trained on MPS (see above).
4. **Crash** during validation-tuning step 2/3 (FP32-AT adv_weight sweep, first candidate aw=0.3):
   - `RuntimeError: Placeholder storage has not been allocated on MPS device!` inside `checked_attack` → `F.cross_entropy` (x/y were CPU tensors while the model was on MPS).
   - A resume checkpoint exists at `runs/milestone3/tuning/FP32-AT_aw0.3/resume_ckpt.pt` (epoch_done=4).
   - Fixed by device-aware tensor creation in `generate_adversarial_examples` (and a y→cpu fix).
   - One more defect introduced by that same batch of edits was found on resume: `direct_int8_grad_diagnostic` referenced an undefined `target_model` (its parameter is `int8_model`) — **fixed 2026-12-03 in this session**.

## What remains (this session)
1. Re-run `tune` (resumable; FP32-Ord kept, AT aw0.3 resumes from epoch 5, aw0.5 runs fresh, then the 8-run QAT grid).
2. `train` (4 seeds × 16 models; per-seed artifacts are resumable).
3. `freeze` (produces `freeze.json` + hash) — then `test-eval` with the printed `CONFIRM_FREEZE` hash.
4. `analyze` (per-seed metrics → mean ± SD, ablations, transfer, efficiency, class analysis, 4 figures).

## Resume / safety notes
- Test partition is strictly blocked by the partition guard until `freeze.json` exists and is confirmed by `test-eval --confirm-freeze`. Nothing in `test/` may be touched before that.
- All results land in `runs/milestone3/` (gitignored); reports go to `reports/milestone3/`.
- Local qnnpack + MPS are for local runs only; the package refuses fbgemm-less environments outside the `--allow-local-engine` local-fallback flag.
- `milestone3/`, `tests/m3/` are untracked; `docs/handoff/` is intentionally untracked too (private transcript).
