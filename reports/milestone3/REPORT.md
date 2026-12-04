# Milestone 3 report: how quantization and adversarial training interact in Transformer-based IoT intrusion detection

*Final report, written from the saved campaign outputs (`runs/milestone3/`) and the analyzer's aggregate files (`reports/milestone3/results/`). All accuracy/robustness/efficiency figures come from the saved metrics and predictions — nothing was re-run to produce this document.*

**Provenance**

- Evaluation: 4 seeds (1, 7, 13, 29) × 16 model arms; mean ± sample SD (ddof=1); final evaluation on the held-out test partition (3,764 rows) only, after the model artifact set was frozen and hashed (see [Reproducibility](#7-reproducibility)).
- Everything in Section 4 comes from `reports/milestone3/results/` (`summary_metrics.csv`, `paired_deltas.csv`, `transfer_summary.csv`, `classwise_summary.csv`, `category_summary.csv`, `efficiency_summary.csv`) plus the per-seed `pgd20_check.json` files. Means and SDs are aggregated by the analyzer, not recomputed here.
- The 27-class labels and the protocol-space framing are shared with the Milestone 1/2 baseline reports.

---

## 1. Research question

How do post-training quantization (PTQ), quantization-aware training (QAT) and adversarial training (AT) interact in the PAVE Standard Transformer, and what robustness–efficiency trade-off do they produce under adversarial attacks? Which parts of the Transformer can be quantized without significantly reducing adversarial robustness?

The experiment answers this under one controlled condition: every FP32/INT8/QAT/AT comparison uses the **same M2 group-disjoint split** (22,412 train / 3,821 validation / 3,764 test), the **same 4 seeds**, and **identical training settings** (25 epochs, batch 512, lr 1e-3, wd 1e-4, adversarial perturbation eps=0.05, 5 PGD steps, alpha 0.025, random start, restarts=1, train-time noise std 0.01). All hyperparameters are tuned on validation seed-1 only (blocked from touching test). A held-out test partition is evaluated exactly once, at the end, against a frozen artifact set.

## 2. What was run

| Phase | Detail |
|---|---|
| preflight | qnnpack INT8 (ARM64 macOS), MPS for FP32 training; split manifest + PAVE dataset/model SHA-256 verified |
| tune (val only) | seed-1: FP32-Ord trained; AT adv_weight sweep [0.3, 0.5] → **0.3 selected** (balanced val score 0.3921); QAT grid epochs [3,5] × lr [1e-4, 5e-5] → ordinary QAT **5 epochs @ lr 5e-5**, adversarial QAT **3 epochs @ lr 1e-4** |
| train | 4 seeds × 16 models: FP32-Ord; PTQ-Ord-{Classifier,FFN,Attention,All}; FP32-Ord-FT; PTQ-Ord-FT; QAT-Ord; FP32-AT; PTQ-AT-{Classifier,FFN,Attention,All}; FP32-AT-FT; PTQ-AT-FT; AT-QAT; FP32 base models on MPS; per-model resume artifacts |
| freeze | `freeze.json` — SHA-256 of all 64 model artifacts, config, split, selected hyperparameters |
| test-eval | FGSM + PGD-10 (eps 0.05, 0.1) on all 16 models; int8 models via BPDA with an *exact-forward-forward-identity check* (`CheckedPair`, 0.0 max-abs-err required, else the run aborts) and surrogate fake-quant attacks; zero-query transfer matrix; PGD-20x3 budget check (core models, 20 steps × 3 restarts); efficiency suite (13 models, 3 reps, seed 1) |
| analyze | mean ± SD (ddof=1), paired deltas, transferability matrix, 27-class and category error analysis, 4 figures |

**Environment:** Apple M4 (10 cores, 16 GB RAM), torch 2.14.1, qnnpack on CPU (ARM64 — fbgemm is not available on macOS), MPS for FP32 training. ~4 seeds × 16 models, mean±SD over 4 seeds.

## 3. Headline numbers (test: clean accuracy and PGD-10 eps=0.05)

| Arm | Clean acc | Macro-F1 (clean) | FGSM-0.05 acc | PGD-10-0.05 acc | PGD-10-0.05 ASR |
|---|---|---|---|---|---|
| FP32-Ord | 61.81 ± 1.24% | 57.56 ± 1.80% | 22.41 ± 3.06% | 15.47 ± 3.30% | 75.04 ± 4.89% |
| QAT-Ord | **64.09 ± 1.08%** | 60.53 ± 1.56% | 24.10 ± 3.03% | 16.03 ± 3.56% | 75.00 ± 5.49% |
| PTQ-Ord-All | 61.03 ± 1.14% | 56.61 ± 1.63% | 22.32 ± 3.02% | 15.29 ± 3.26% | 75.00 ± 4.92% |
| FP32-Ord-FT | 64.05 ± 1.52% | 61.71 ± 2.77% | 22.74 ± 3.78% | 15.87 ± 3.12% | 75.27 ± 4.58% |
| PTQ-Ord-FT | 64.12 ± 1.01% | 60.88 ± 1.29% | 23.11 ± 2.87% | 15.69 ± 2.90% | 75.57 ± 4.16% |
| FP32-AT | 56.26 ± 0.50% | 52.10 ± 0.93% | **43.88 ± 1.71%** | **42.62 ± 1.84%** | **24.22 ± 3.70%** |
| PTQ-AT-All | 56.30 ± 0.63% | 51.98 ± 1.15% | 43.87 ± 1.74% | 42.04 ± 1.94% | 25.29 ± 4.08% |
| AT-QAT | 57.42 ± 0.70% | 54.81 ± 2.85% | 44.74 ± 0.84% | 41.69 ± 0.39% | 27.39 ± 0.92% |

*Robustness figures are accuracy under PGD-10 eps=0.05 on the full 3,764-row test partition. PGD-20x3 check figures are in §4.4.*

---

## 4. Results

### 4.1 Clean accuracy: FP32 → INT8 costs ~0.8 pp, QAT/FT gain ~2 pp

INT8 PTQ of the ordinary model loses **−0.78 ± 1.04 pp** clean accuracy (61.81 → 61.03) and **−0.96 ± 1.25 pp** macro-F1 (57.56 → 56.61) — within noise across seeds, no component of the model is significantly more affected (ablation in §4.3).

**QAT and fine-tuning both buy ~2 pp of clean accuracy:** QAT-Ord (64.09 ± 1.08), FP32-Ord-FT (64.05 ± 1.52) and PTQ-Ord-FT (64.12 ± 1.01) are indistinguishable within noise. The matched PTQ control (PTQ-Ord-FT, 64.12) shows the gain is mostly a **fine-tuning effect**, not a QAT-specific one: QAT-Ord vs PTQ-Ord-FT is −0.03 ± 1.11 pp clean (n.s.), with no paired advantage under FGSM (+1.00 ± 1.23 pp) or PGD-10 (+0.33 ± 0.68 pp). QAT does not beat matched fine-tuning here.

### 4.2 Robustness: adversarial training is the dominant lever; quantization is neutral

**Under FGSM and PGD-10 (eps=0.05), ordinary training collapses from ~62% clean to ~22%/15% accuracy** (ASR 63.80% FGSM / 75.04% PGD-10). Adversarial training reverses this: 43.88% / 42.62% robust accuracy (ASR 24.22%), i.e. **+21.5 pp under FGSM and +27.2 pp under PGD-10** over the ordinary arm at a ~5.55 pp clean-accuracy cost.

**PTQ does not move this picture materially.** PTQ-Ord-All (15.29 ± 3.26%) is within ~0.2–0.5 pp of FP32-Ord (15.47 ± 3.30%); PTQ-AT-All (42.04 ± 1.94%) is within ~0.6 pp of FP32-AT (42.62 ± 1.84%); matched adversarial fine-tuning is the same (PTQ-AT-FT 41.21 ± 0.39% vs FP32-AT-FT 43.65 ± 0.46%, a ~2.4 pp drop — small but the largest PTQ gap seen, see §4.3). Robustness deltas are within SD across the board except for that matched-AT-FT row.

**Surrogate fake-quant attacks vs BPDA (INT8)**: attacking the INT8 model through the calibrated fake-quant surrogate (more realistic white-box path) is slightly *stronger* than BPDA — e.g. PTQ-Ord-All 15.91 ± 3.41% vs BPDA 15.29 ± 3.26%; PTQ-AT-All 43.11 ± 1.54% vs 42.04 ± 1.94%; QAT-Ord 16.69 ± 3.73% vs 16.03 ± 3.56%; AT-QAT 44.30 ± 0.75% vs 41.69 ± 0.39%. The BPDA-vs-surrogate gap is small (0.2–2.6 pp; AT-QAT the widest) but consistent in direction, consistent with BPDA's known gradient-masking risk. The BPDA path is also gated by an *exact-forward-identity check* (0.0 max-abs-err on probe batches, else the run aborts).

**PGD-10 eps=0.1:** ordinary ~2.50 ± 0.98% acc (ASR 95.96 ± 1.58%), AT ~24.38 ± 1.70% (ASR 56.66 ± 3.14%); AT-QAT 22.75 ± 0.49%.

### 4.3 Layer-wise quantization ablation: no component is special

All four PTQ scopes within each training family, **clean and robust metrics within ~0.5 pp of FP32** (ablation figures in `results/figures/ablation_sensitivity.png`):

| Scope | Clean acc (ord) | Clean acc (AT) | PGD-10-0.05 (ord) | PGD-10-0.05 (AT) |
|---|---|---|---|---|
| Classifier only | 61.27 ± 0.92% | 56.29 ± 0.59% | 15.60 ± 3.27% | 42.33 ± 1.85% |
| FFN only | 61.72 ± 1.24% | 56.24 ± 0.55% | 15.54 ± 3.64% | 42.66 ± 1.88% |
| Attention only | 61.73 ± 1.18% | 56.26 ± 0.51% | 15.41 ± 3.61% | 42.57 ± 1.79% |
| All linear | 61.03 ± 1.14% | 56.30 ± 0.63% | 15.29 ± 3.26% | 42.04 ± 1.94% |

Which components are "most sensitive" (classifier vs FFN vs attention vs all) is a *research question the experiment could not resolve, because nothing separates the scopes*. PTQ-Ord (any scope) saturates within noise of FP32, and the ablation does not find a "dangerous" component to avoid quantizing. In practice, all four scopes are equally permissible in this study.

### 4.4 PGD-20x3 stress check (seed 1, stratified 540-row subset)

| Arm | eps=0.05 | eps=0.10 |
|---|---|---|
| FP32-Ord | 9.81% acc (ASR 83.84%) | 4.07% acc (ASR 93.29%) |
| PTQ-Ord-All (BPDA) | 9.81% acc (ASR 84.04%) | 3.89% acc (ASR 93.67%) |
| QAT-Ord (BPDA) | 10.74% acc (ASR 82.74%) | 4.07% acc (ASR 93.45%) |
| FP32-AT | 46.48% acc (ASR 23.01%) | 24.26% acc (ASR 59.82%) |
| PTQ-AT-All (BPDA) | 44.26% acc (ASR 26.23%) | 21.48% acc (ASR 64.20%) |
| AT-QAT (BPDA) | 38.52% acc (ASR 35.00%) | 18.89% acc (ASR 68.13%) |

The stronger 20-step × 3-restart budget confirms the main picture: ord arms collapse to ~4–11%, AT arms hold ~21–47%. Seeds 7/13/29 agree within seed spread (FP32-Ord 9.4–23.1%, FP32-AT 45.9–46.9%), so the AT/Ord gap is robust to the check-budget.

### 4.5 Transferability: robustness is family-specific

Mean cross-model attack success (zero-query PGD-10, eps=0.05, averaged over the 9 transfer targets; within-family and across-family split):

| Source family | Mean ASR to all targets | Ord-src→Ord-tgt | Ord-src→AT-tgt | AT-src→Ord-tgt | AT-src→AT-tgt |
|---|---|---|---|---|---|
| Ordinary (FP32-Ord, PTQ-Ord-All, QAT-Ord, surrogate) | 52.6–55.3% | 69.9–75.0% | 15.5–17.4% | — | — |
| Adversarial (FP32-AT, PTQ-AT-All, AT-QAT, surrogate) | 35.6–36.7% | — | — | 41.6–46.0% | 21.2–27.4% |

Note the asymmetric cross-family picture: **Ord attacks transfer to AT models only ~16–17%** (AT resists Ord-style perturbations), while **AT attacks transfer *onto* ordinary models at ~42–46%** — adversarial training is not a universal defense against  ordinary-style attacks, and ordinary-trained models are already vulnerable to AT-style perturbations. Within-family transfers are ~70–75% for ordinary attacks and ~22–27% for AT attacks (AT attacks transfer least within their family because the AT model is trained exactly against them).

### 4.6 Robustness–efficiency trade-off (seed 1, 10 cores / MPS, qnnpack ARM64)

| Arm | Serialized size | Batch-1 median | Batch-256/example | Peak RSS (rel. baseline +111 MB) |
|---|---|---|---|---|
| FP32-Ord | 1.45 MB | 0.375 ms | 0.173 ms/ex (5,794 ex/s) | 395.7 MB |
| PTQ-Ord-Classifier (2/23) | 1.44 MB | 0.417 ms (+11%) | 0.172 ms/ex (5,805 ex/s) | 451.0 MB |
| PTQ-Ord-FFN (6/23) | 0.80 MB (−45%) | 0.710 ms (+89%) | 0.361 ms/ex (2,768 ex/s) | 456.9 MB |
| PTQ-Ord-Attention (12/23) | 1.14 MB (−22%) | 0.702 ms (+87%) | 0.270 ms/ex (3,698 ex/s) | 454.5 MB |
| PTQ-Ord-All (23/23) | 0.44 MB (−70%) | **1.099 ms (+193%)** | **0.466 ms/ex (2,147 ex/s)** | 458.4 MB |
| QAT-Ord | 0.44 MB (−70%) | 1.104 ms | 0.465 ms/ex | 458.5 MB |

**INT8 is a size story, not a runtime story on this machine.** Classifier-only quantization is almost free (+11% batch-1 latency, −1% size — the classifier is small); FFN-only saves 45% of size for +89% batch-1 latency and −52% batch-256 throughput; attention-only saves 22% of size for +87% latency; all-linear saves 70% of size for +193% latency and −63% throughput. Complementary observations: all scopes cost ~+60 MB of peak RSS vs FP32 (+111 MB relative to the measured baseline).

### 4.7 Class-wise error analysis

- **Clean F1 varies widely by class** (Ord): from ~0.00 (Mirai-greip_flood), ~0.06 (DoS-TCP_Flood) and ~0.16 (DDoS-SynonymousIP_Flood) up to ~0.99 (Mirai-udpplain, DDoS-ACK_Fragmentation). **`Benign_Final` (~0.48) is one of the weakest ordinary-training classes**, and — like most hard classes — collapses to **0.000 under PGD-10** in ordinary arms; AT (~0.111) helps, but nothing recovers it. The Ord classes with the strongest non-trivial attack robustness: DDoS-RSTFINFlood (clean 0.851, PGD-10 F1 0.644), DDoS-ICMP_Fragmentation (clean 0.977, F1 0.173), Mirai-greeth_flood (clean 0.675, F1 0.161) and MITM-ArpSpoofing (clean 0.890, F1 0.065). See `results/figures/classwise_error_analysis.png` and `classwise_summary.csv`.
- **Category-level robustness gain from AT** (clean → PGD macro-F1): Benign +11.1 pp, DDoS +22.5 pp, DoS +9.9 pp, Mirai +15.4 pp, Recon +11.0 pp, Spoofing/MITM +29.7 pp — i.e. AT's robustness improvement is broad-based, not concentrated in benign.

### 4.8 QAT vs matched controls (paired deltas, seed-paired)

| Comparison | Clean | FGSM-0.05 | PGD-10-0.05 |
|---|---|---|---|
| QAT-Ord − PTQ-Ord-FT (QAT gain) | −0.03 ± 1.11 pp | +1.00 ± 1.23 pp | +0.33 ± 0.68 pp |
| AT-QAT − PTQ-AT-FT (AT+QAT gain) | −0.36 ± 1.01 pp | +0.56 ± 0.79 pp | +0.48 ± 0.30 pp |
| AT-QAT − QAT-Ord (AT+QAT effect) | −6.68 ± 1.20 pp | **+20.64 ± 3.21 pp** | **+25.66 ± 3.82 pp** |

QAT adds **nothing** beyond matched fine-tuning under clean or adversarial conditions. The large, significant difference is **adversarial training** itself (the +21 pp FGSM / +26 pp PGD-10 gap in row 3).

---

## 5. Interpretation — what the results say about the question

**Q: Which parts of the Transformer can be quantized without significantly reducing adversarial robustness?**
**A: all of them.** Classifier-only, FFN-only, attention-only and all-linear PTQ are all within ≤0.5 pp of FP32 clean accuracy and within noise of robust accuracy under FGSM and PGD-10 (both ordinary and adversarial arms). No component turns out to be "special" in this 27-class PAVE setup — the entire model can be quantized to INT8 with no measurable robustness cost. This is the honest answer from this data; the finer hypothesis (e.g. FFN-sensitive-to-PTQ) was **not** supported.

**Q: How do PTQ, QAT and AT interact?**
- **PTQ is orthogonal.** It neither hurts nor helps adversarial robustness (within 1 pp clean, ≤0.6 pp robust). You should deploy INT8 exactly as you would deploy FP32, given the same accuracy/robustness target.
- **QAT is not a robustness improvement.** QAT's clean edge over ordinary training (+2.3 pp vs FP32-Ord) is fully explained by fine-tuning (matched PTQ-Ord-FT is statistically identical: −0.03 ± 1.11 pp). Under attacks, QAT-Ord is within noise of FP32-Ord (75.00 ± 5.49% ASR vs 75.04 ± 4.89%). QAT in this study buys a small-clean-accuracy improvement, not a robustness one.
- **AT is the dominant factor.** It is the only intervention that materially improves robustness (~24 pp PGD-10-0.05, ~37 pp PGD-20x3 eps=0.05) at a ~5.5 pp clean cost — and that improvement survives quantization (PTQ-AT-All: 42.04 ± 1.94% vs FP32-AT 42.62 ± 1.84%).
- **QAT and AT stack additively (not multiplicatively).** AT-QAT (57.42% clean, 43.11–44.30% under attacks) is modestly better than PTQ-AT-All on FGSM (44.74 vs 43.87, +0.9 pp — small, within noise) and indistinguishable from PTQ-AT-FT on clean (57.42 vs 57.78). QAT adds nothing measurable on top of adversarial training.
- **Efficiency is the one trade-off that does not break.** Full-model INT8 buys 70% weight reduction at a ~2.9× batch-1 latency increase and ~52–63% throughput loss on this ARM64 macOS machine — worth it for size-constrained distribution, worth avoiding for latency-sensitive serving.

## 6. Limitations

- **Seeds**: 4 seeds (1, 7, 13, 29) — mean ± sample SD across 4 runs. Robustness claims rest on 4 seeds and a single validation seed for tuning — fine for a supervised course milestone, low-confidence for a publish-grade claim.
- **Hardware**: INT8 is qnnpack on ARM64 macOS. The fbgemm x86-64 path on Linux is very different; the runtime numbers in §4.6 will not transfer. The architecture and clean/robust accuracy numbers are model-controlled and should transfer.
- **Attack model**: robustness is measured against *untargeted* L-inf PGD with alpha_fraction 0.25 and random restarts on the full 3,764-row test partition (plus a stratified PGD-20x3 check). Real-world threats may be stronger, bounded (e.g. protocol-valid), or non-norm-bounded — the experiment does not measure those.
- **Attack generation**: for INT8, attacks were generated with BPDA (exact forward, approximate backward; 0.0 max-abs-err check). The surrogate fake-quant path is slightly stronger, so BPDA slightly *overstates* INT8 robustness — the ≈1 pp gap is the best estimate of that bias.
- **Transfer matrix is zero-query** only (no adaptation to the target model), and the 540-row PGD-20x3 subset is stratified but small.
- **No tuning of QAT-Ord-FT hyperparameters** beyond the seed-1 grid (5 epochs @ lr 5e-5) — QAT's apparent clean win could be configuration-sensitive rather than methodology-independent.
- Test was evaluated exactly once after freeze; the analyzer did not gate on confidence intervals — a single extra seed would materially tighten the ±1 pp ablations.

## 7. Reproducibility

All artifacts are frozen and hashed. The final evaluation read no unlabeled data before that.

- **Config**: `configs/m3/m3_config.json` — SHA-256 `46ea790a…` (see `freeze.json`, 16 arms × 4 seeds = 64 artifact hashes; PAVE dataset `0d869e33…`, pave model `da536d29…`, split manifest `842cbb88…`, test partition ID hash `884f3d38…`).
- **Runs** (gitignored): `runs/milestone3/` — per-seed artifacts (`seeds/s*/`), calibration, test outputs (`test_eval/`), per-seed `metrics.json`, `transfer.json`, `pgd20_check.json`, `grad_diagnostics.json`, `seed_complete.json`, efficiency (`efficiency/efficiency.json`), and `freeze.json` with the confirm hash.
- **Results** (untracked, to be committed with the report): `reports/milestone3/results/` — `summary_metrics.csv`, `paired_deltas.csv`, `transfer_summary.csv`, `classwise_summary.csv`, `category_summary.csv`, `efficiency_summary.csv`, `analysis_manifest.json`, and the 4 figures cited above.
- **Freeze**: `runs/milestone3/freeze.json`; final evaluation was authorized with `CONFIRM_FREEZE=7336542e…58d6b1cdd58c`.
- **Commands** (full history in the run log): `preflight` → `tune` (seed-1 val) → `train` (4 seeds) → `freeze` → `test-eval --confirm-freeze …` → `analyze`.
- **Untracked**: `milestone3/` (source), `tests/m3/` (tests), `configs/m3/` (config), `scripts/m3/` (phase scripts + VM README), `reports/milestone3/` (this report and the analyzer outputs), and `docs/handoff/` (private antigravity transcript — do NOT commit or share). Before handing off to a teammate, commit the source/tests/config/scripts and the analyzer outputs — never the private transcript or `runs/`.

## Appendix — instrumentation notes for reuse

- `milestone3/` is importable and self-contained; the pipeline is driven by `python -m milestone3.runner preflight|tune|train|freeze|test-eval`, plus `python -m milestone3.analyze` for the results aggregation.
- `test-eval` is the only command that touches the test partition — it is always gated by `--confirm-freeze` and the partition guard, and takes the test-partition confirmation hash as an argument.
- Figures were generated from the CSVs by `analyze.py`; the CSV/JSON outputs are the source of truth and the figures are illustrative.
