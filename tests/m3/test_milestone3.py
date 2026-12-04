"""Unit and integration tests for Milestone 3 package."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from milestone3.analyze import analyze_run
from milestone3.attacks import (AttackInvariantError, RowTiedModel, build_surrogate, checked_attack,
                                direct_int8_grad_diagnostic, evaluate_transfer, generate_adversarial_examples)
from milestone3.common import ROOT, make_model, resolve_backend
from milestone3.data import PartitionGuardError, load_arrays, verify_eval_freeze
from milestone3.quantization import (EXPECTED_ISLANDS, SCOPES, bpda_model, calibration_subset,
                                     load_int8, ptq_convert, save_quantized, selected_names)
from milestone3.runner import main as runner_main
from milestone3.training import finetune_fp32_or_qat


ARCH = {
    "input_dim": 39,
    "d_model": 96,
    "n_heads": 4,
    "n_layers": 3,
    "d_ff": 384,
    "n_classes": 27,
    "max_seq_len": 50,
    "dropout": 0.1,
}


def _backend() -> str:
    return resolve_backend("fbgemm", allow_local_fallback=True)


def test_partition_guard_blocks_test_without_freeze(tmp_path):
    with pytest.raises(PartitionGuardError):
        load_arrays(partitions=("train", "test"))
    fake_freeze = tmp_path / "freeze.json"
    fake_freeze.write_text(json.dumps({"test_partition_id_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(PartitionGuardError):
        verify_eval_freeze(fake_freeze, "wrong_sha")


def test_layerwise_scopes_ptq_reload_and_bpda(tmp_path):
    backend = _backend()
    torch.manual_seed(1)
    model = make_model(ARCH).eval()
    rng = np.random.default_rng(7)
    tr_x = rng.uniform(0.0, 1.0, size=(54, 39)).astype(np.float32)
    tr_y = np.tile(np.arange(27), 2)
    tr_ids = np.arange(54)
    calib = calibration_subset(tr_x, tr_y, tr_ids, per_class=2, split_seed=20270)

    for scope in SCOPES:
        names = selected_names(model, scope)
        assert len(names) == EXPECTED_ISLANDS[scope]
        q, meta = ptq_convert(model, calib, scope=scope, backend=backend)
        out_dir = tmp_path / f"ptq_{scope}"
        save_quantized(out_dir, q, meta, ARCH, calib["x"], model)
        reloaded = load_int8(out_dir / "state.pt", model, calib["x"])
        with torch.inference_mode():
            assert torch.equal(q(calib["x"][:8])["logits"], reloaded(calib["x"][:8])["logits"])

        bpda = bpda_model(q, meta["requested"], calib["x"][:4])
        res = generate_adversarial_examples(
            bpda, q, tr_x[:12], tr_y[:12], tr_ids[:12],
            kind="pgd", epsilon=0.05, steps=2, alpha=0.0125, restarts=1,
            random_start=True, seed=5, source_type="bpda_int8",
            batch_size=6, use_checked_pair=True,
        )
        assert res["bpda_max_abs_err"] == 0.0
        assert res["summary"]["max_linf"] <= 0.05 + 2e-6


def test_direct_int8_grad_diagnostic_and_surrogate_and_transfer():
    backend = _backend()
    torch.manual_seed(2)
    model = make_model(ARCH).eval()
    rng = np.random.default_rng(8)
    tr_x = rng.uniform(0.0, 1.0, size=(54, 39)).astype(np.float32)
    tr_y = np.tile(np.arange(27), 2)
    tr_ids = np.arange(54)
    calib = calibration_subset(tr_x, tr_y, tr_ids, per_class=2, split_seed=20270)

    q, _ = ptq_convert(model, calib, scope="all_linear", backend=backend)
    diag = direct_int8_grad_diagnostic(q, tr_x[:16], tr_y[:16], batch_size=8)
    assert diag["usable"] is False
    assert diag["undefined_or_zero_fraction"] == 1.0

    rng_before = torch.get_rng_state().clone()
    surr, _ = build_surrogate(model, calib["x"], scope="all_linear", backend=backend)
    assert torch.equal(rng_before, torch.get_rng_state())

    res = generate_adversarial_examples(
        surr, q, tr_x[:16], tr_y[:16], tr_ids[:16],
        kind="fgsm", epsilon=0.05, steps=1, alpha=None, restarts=1,
        random_start=False, seed=9, source_type="surrogate_fakequant", batch_size=8,
    )
    tr = evaluate_transfer(res["x_adv"], res["pred_clean"], model, tr_x[:16], tr_y[:16], batch_size=8)
    assert tr["n"] == 16
    assert 0.0 <= tr["target_accuracy_under_attack"] <= 1.0


def test_at_qat_finetune_preserves_observers_and_converts(tmp_path):
    backend = _backend()
    torch.manual_seed(3)
    parent = make_model(ARCH).eval()
    ckpt_path = tmp_path / "parent.pt"
    torch.save({"state_dict": parent.state_dict(), "architecture": ARCH}, ckpt_path)

    rng = np.random.default_rng(9)
    tr_x = rng.uniform(0.0, 1.0, size=(54, 39)).astype(np.float32)
    tr_y = np.tile(np.arange(27), 2)
    va_x = rng.uniform(0.0, 1.0, size=(27, 39)).astype(np.float32)
    va_y = np.arange(27)
    tr_ids = np.arange(54)
    calib = calibration_subset(tr_x, tr_y, tr_ids, per_class=2, split_seed=20270)
    val_pgd_sub = {"x": va_x, "y": va_y, "ids": np.arange(27)}

    cfg = json.loads((ROOT / "configs" / "m3" / "m3_config.json").read_text(encoding="utf-8"))
    cfg["training"]["batch_size"] = 27
    cfg["adversarial"]["steps"] = 2
    out_dir = tmp_path / "at_qat"
    res = finetune_fp32_or_qat(
        variant="AT-QAT", parent_ckpt=ckpt_path, seed=1,
        train_x=tr_x, train_y=tr_y, val_x=va_x, val_y=va_y, val_pgd_sub=val_pgd_sub,
        calibration=calib, cfg=cfg, out_dir=out_dir, qat=True, adversarial=True,
        epochs=1, lr=1e-4, adv_weight=0.5, scope="all_linear", backend=backend, threads=1,
    )
    assert (out_dir / "state.pt").is_file()
    assert (out_dir / "preconvert_fakequant.pt").is_file()
    assert (out_dir / "conversion.json").is_file()
    assert res["log"]["best_epoch"] == 1


def test_checked_attack_invariants():
    torch.manual_seed(4)
    model = make_model(ARCH).eval()
    row_model = RowTiedModel(model).eval()
    x = torch.rand(8, 39)
    y = torch.arange(8)
    report = {}
    x_adv = checked_attack(row_model, x, y, kind="pgd", epsilon=0.05, steps=2, alpha=0.0125, restarts=1, report=report)
    assert all(report.values())
    assert float((x_adv - x).abs().max()) <= 0.05 + 2e-6
    with pytest.raises(AttackInvariantError):
        bad_x = x.clone()
        bad_x[0, 0] = float("nan")
        checked_attack(row_model, bad_x, y, kind="fgsm", epsilon=0.05)


def test_smoke_end_to_end(tmp_path):
    smoke_dir = tmp_path / "m3_smoke"
    rc = runner_main(["smoke", "--run-dir", str(smoke_dir), "--allow-local-engine"])
    assert rc == 0
    assert (smoke_dir / "smoke_checks.json").is_file()
    assert (smoke_dir / "efficiency" / "efficiency.json").is_file()
    checks = json.loads((smoke_dir / "smoke_checks.json").read_text(encoding="utf-8"))
    assert checks["bpda_max_abs_err"] == 0.0


def test_analyze_multiseed_and_figures(tmp_path):
    from milestone3.runner import ALL_MODELS, MODEL_META

    rng = np.random.default_rng(123)
    seeds = [1, 7, 13, 29]
    y_ref = np.tile(np.arange(27), 4)
    ids_ref = np.arange(len(y_ref))
    focus = [
        ("FP32-Ord", "fp32_direct"),
        ("PTQ-Ord-All", "bpda_int8"),
        ("QAT-Ord", "bpda_int8"),
        ("FP32-AT", "fp32_direct"),
        ("PTQ-AT-All", "bpda_int8"),
        ("AT-QAT", "bpda_int8"),
    ]
    for s in seeds:
        tdir = tmp_path / "seeds" / f"s{s}" / "test_eval"
        tdir.mkdir(parents=True, exist_ok=True)
        metrics_rows = []
        for m in ALL_MODELS:
            kind = MODEL_META[m]["kind"]
            scope = MODEL_META[m]["scope"]
            src = "bpda_int8" if kind == "int8" else "fp32_direct"
            clean_acc = float(0.60 + 0.01 * rng.normal())
            metrics_rows.append({
                "seed": s, "model": m, "kind": kind, "scope": scope, "source": "clean",
                "attack": "clean", "epsilon": 0.0, "n": len(y_ref),
                "clean_accuracy": clean_acc, "accuracy_under_attack": clean_acc,
                "robust_accuracy": clean_acc, "macro_f1": clean_acc - 0.04,
                "attack_success_rate": 0.0, "bpda_max_abs_err": None, "seconds": 0.1,
            })
            for eps in (0.05, 0.10):
                adv_acc = max(0.05, clean_acc - (0.15 if "AT" in m else 0.45) * (eps / 0.10))
                metrics_rows.append({
                    "seed": s, "model": m, "kind": kind, "scope": scope, "source": src,
                    "attack": "pgd10", "epsilon": eps, "n": len(y_ref),
                    "clean_accuracy": clean_acc, "accuracy_under_attack": adv_acc,
                    "robust_accuracy": adv_acc, "macro_f1": max(0.03, adv_acc - 0.03),
                    "attack_success_rate": 1.0 - adv_acc, "bpda_max_abs_err": 0.0 if kind == "int8" else None,
                    "seconds": 0.2,
                })
        for m, src in focus:
            pred_c = y_ref.copy()
            pred_c[rng.random(len(y_ref)) < 0.3] = rng.integers(0, 27, size=len(y_ref))[0]
            np.savez_compressed(tdir / f"clean_{m}.npz", ids=ids_ref, y=y_ref, pred=pred_c)
            pred_a = y_ref.copy()
            pred_a[rng.random(len(y_ref)) < 0.6] = rng.integers(0, 27, size=len(y_ref))[0]
            np.savez_compressed(tdir / f"atk_{m}_{src}_pgd10_eps0.1.npz", ids=ids_ref, y=y_ref, pred_clean=pred_c, pred_adv=pred_a, linf=np.full(len(y_ref), 0.1))

        transfer_rows = []
        for src in ("FP32-Ord", "PTQ-Ord-All", "FP32-AT", "PTQ-AT-All"):
            for tgt in ("FP32-Ord", "PTQ-Ord-All", "FP32-AT", "PTQ-AT-All"):
                transfer_rows.append({
                    "seed": s, "source_model": src, "source_grad_type": "fp32_direct",
                    "target_model": tgt, "attack": "pgd10", "epsilon": 0.10, "n": len(y_ref),
                    "target_clean_accuracy": 0.6, "target_accuracy_under_attack": 0.2,
                    "target_robust_accuracy": 0.2, "transfer_asr_on_target_clean_correct": 0.65,
                    "transfer_asr_on_mutual_clean_correct": 0.70, "mutual_clean_correct_count": 50,
                })
        (tdir / "metrics.json").write_text(json.dumps(metrics_rows), encoding="utf-8")
        (tdir / "transfer.json").write_text(json.dumps(transfer_rows), encoding="utf-8")

    eff_dir = tmp_path / "efficiency"
    eff_dir.mkdir(parents=True, exist_ok=True)
    eff_summary = {}
    for idx, m in enumerate(["FP32-Ord", "PTQ-Ord-Classifier", "PTQ-Ord-All", "QAT-Ord", "FP32-AT", "PTQ-AT-All", "AT-QAT"]):
        eff_summary[m] = {
            "n_runs": 3, "kind": "int8" if ("PTQ" in m or "QAT" in m) else "fp32", "scope": "all_linear",
            "state_dict_bytes": 500000 if ("PTQ" in m or "QAT" in m) else 1450000,
            "batch1_median_ms": 3.0 + 0.2 * idx, "batch1_p95_ms": 3.5 + 0.2 * idx,
            "batch256_per_example_ms": 1.1 + 0.05 * idx, "batch256_throughput_samples_per_s": 800.0,
            "peak_memory_mb": 450.0, "peak_above_baseline_mb": 120.0, "peak_memory_metric": "VmHWM",
        }
    (eff_dir / "efficiency.json").write_text(json.dumps({"summary": eff_summary}), encoding="utf-8")

    out_dir = tmp_path / "analysis_out"
    manifest = analyze_run(tmp_path, ROOT / "configs" / "m3" / "m3_config.json", out_dir)
    assert manifest["n_classes"] == 27
    for fn in ("summary_metrics.csv", "paired_deltas.csv", "transfer_summary.csv",
               "classwise_summary.csv", "category_summary.csv", "efficiency_summary.csv"):
        assert (out_dir / fn).is_file()
    for fig in ("ablation_sensitivity.png", "robustness_efficiency_tradeoff.png",
                "transfer_heatmap.png", "classwise_error_analysis.png"):
        assert (out_dir / "figures" / fig).is_file()

