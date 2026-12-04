"""Milestone 3 campaign runner: preflight, smoke, validation tuning, 4-seed train/PTQ/QAT, freeze, and test-eval."""
from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import psutil
import torch

from .attacks import (build_surrogate, direct_int8_grad_diagnostic, evaluate_predictions,
                      evaluate_transfer, generate_adversarial_examples)
from .common import (ROOT, atomic_json, derived_seed, make_model, model_state_hash,
                     resolve_backend, sha256_file, verify_dataset_and_pave)
from .data import id_hash, load_arrays, stratified_cap, verify_eval_freeze
from .efficiency import run_efficiency_suite
from .quantization import SCOPES, bpda_model, calibration_subset, load_int8, ptq_convert, save_quantized
from .training import _score_metrics, finetune_fp32_or_qat, train_base_model

logging.basicConfig(level=logging.INFO, format="%(asctime)sZ [%(levelname)s] %(message)s", datefmt="%Y-%m-%dT%H:%M:%S")
log = logging.getLogger("m3")

DEFAULT_CONFIG = ROOT / "configs" / "m3" / "m3_config.json"

ALL_MODELS = [
    "FP32-Ord",
    "PTQ-Ord-Classifier",
    "PTQ-Ord-FFN",
    "PTQ-Ord-Attention",
    "PTQ-Ord-All",
    "FP32-Ord-FT",
    "PTQ-Ord-FT",
    "QAT-Ord",
    "FP32-AT",
    "PTQ-AT-Classifier",
    "PTQ-AT-FFN",
    "PTQ-AT-Attention",
    "PTQ-AT-All",
    "FP32-AT-FT",
    "PTQ-AT-FT",
    "AT-QAT",
]

MODEL_META = {
    "FP32-Ord": {"kind": "fp32", "scope": "none", "parent": None},
    "PTQ-Ord-Classifier": {"kind": "int8", "scope": "classifier", "parent": "FP32-Ord"},
    "PTQ-Ord-FFN": {"kind": "int8", "scope": "ffn", "parent": "FP32-Ord"},
    "PTQ-Ord-Attention": {"kind": "int8", "scope": "attention", "parent": "FP32-Ord"},
    "PTQ-Ord-All": {"kind": "int8", "scope": "all_linear", "parent": "FP32-Ord"},
    "FP32-Ord-FT": {"kind": "fp32", "scope": "none", "parent": "FP32-Ord"},
    "PTQ-Ord-FT": {"kind": "int8", "scope": "all_linear", "parent": "FP32-Ord-FT"},
    "QAT-Ord": {"kind": "int8", "scope": "all_linear", "parent": "FP32-Ord"},
    "FP32-AT": {"kind": "fp32", "scope": "none", "parent": None},
    "PTQ-AT-Classifier": {"kind": "int8", "scope": "classifier", "parent": "FP32-AT"},
    "PTQ-AT-FFN": {"kind": "int8", "scope": "ffn", "parent": "FP32-AT"},
    "PTQ-AT-Attention": {"kind": "int8", "scope": "attention", "parent": "FP32-AT"},
    "PTQ-AT-All": {"kind": "int8", "scope": "all_linear", "parent": "FP32-AT"},
    "FP32-AT-FT": {"kind": "fp32", "scope": "none", "parent": "FP32-AT"},
    "PTQ-AT-FT": {"kind": "int8", "scope": "all_linear", "parent": "FP32-AT-FT"},
    "AT-QAT": {"kind": "int8", "scope": "all_linear", "parent": "FP32-AT"},
}


def load_cfg(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _split_dir(cfg: dict) -> Path:
    p = Path(cfg["split_dir"])
    return p if p.is_absolute() else (ROOT / p)


def _train_device(cfg: dict) -> str:
    req = cfg.get("execution", {}).get("train_device", "cpu")
    if req == "mps" and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _dataset_path(cfg: dict) -> Path:
    p = Path(cfg["dataset_path"])
    return p if p.is_absolute() else (ROOT / p)


def _load_fp32(ckpt_path: Path, arch: dict) -> torch.nn.Module:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    m = make_model(arch).cpu().eval()
    m.load_state_dict(payload["state_dict"], strict=True)
    return m


def _make_val_pgd_sub(arrays: dict, per_class: int, split_seed: int) -> dict:
    val = arrays["validation"]
    local = stratified_cap(np.arange(len(val["y"])), val["y"], per_class, derived_seed("val-pgd-sub", split_seed))
    return {"ids": val["ids"][local], "x": val["x"][local], "y": val["y"][local]}


def _ensure_calibration(seed_dir: Path, arrays: dict, cfg: dict) -> dict:
    calib_dir = seed_dir / "calibration"
    calib_dir.mkdir(parents=True, exist_ok=True)
    id_file = calib_dir / "calibration.json"
    tensor_file = calib_dir / "calibration_x.pt"
    calib = calibration_subset(
        arrays["train"]["x"], arrays["train"]["y"], arrays["train"]["ids"],
        per_class=int(cfg["quantization"]["calibration_per_class"]),
        split_seed=arrays["_meta"]["split_seed"],
        seq_len=int(cfg["sequence"]["length"]),
    )
    if not id_file.is_file() or not tensor_file.is_file():
        atomic_json(id_file, {k: v for k, v in calib.items() if k != "x"})
        torch.save(calib["x"], tensor_file)
    return calib


def _run_ptq_variant(model_name: str, parent_ckpt: Path, calib: dict, out_dir: Path,
                     cfg: dict, backend: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "state.pt"
    conv_path = out_dir / "conversion.json"
    if state_path.is_file() and conv_path.is_file():
        return state_path
    meta_spec = MODEL_META[model_name]
    arch = cfg["architecture"]
    parent = _load_fp32(parent_ckpt, arch)
    q, meta = ptq_convert(
        parent, calib, scope=meta_spec["scope"], backend=backend,
        batch_size=int(cfg["quantization"]["calibration_batch_size"]),
    )
    meta["variant"] = model_name
    save_quantized(out_dir, q, meta, arch, calib["x"], parent)
    return state_path


def _model_artifact_path(seed_dir: Path, model_name: str) -> Path:
    suffix = "state.pt" if MODEL_META[model_name]["kind"] == "int8" else "checkpoint.pt"
    if model_name in ("FP32-Ord", "FP32-AT"):
        return seed_dir / "models" / model_name / "best_val.pt"
    return seed_dir / "models" / model_name / suffix


def _load_any_model(seed_dir: Path, model_name: str, calib_x: torch.Tensor, arch: dict):
    spec = MODEL_META[model_name]
    art = _model_artifact_path(seed_dir, model_name)
    if spec["kind"] == "fp32":
        return _load_fp32(art, arch), None
    parent_art = _model_artifact_path(seed_dir, spec["parent"])
    parent = _load_fp32(parent_art, arch)
    q = load_int8(art, parent, calib_x)
    return q, parent


# --------------------------------------------------------------------- preflight
def cmd_preflight(args) -> int:
    cfg = load_cfg(args.config)
    backend = resolve_backend(cfg["quantization"]["backend"], allow_local_fallback=args.allow_local_engine)
    pave = verify_dataset_and_pave(_dataset_path(cfg))
    arrays = load_arrays(_split_dir(cfg), ("train", "validation"), dataset_path=_dataset_path(cfg))
    out = {
        "status": "PASS",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "quantized_backend": backend,
        "supported_engines": list(torch.backends.quantized.supported_engines),
        "cpu_cores": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "disk_free_gb": round(psutil.disk_usage(ROOT).free / (1024**3), 2),
        "pave": pave,
        "split_manifest_sha256": arrays["_meta"]["manifest_sha256"],
        "partition_rows": arrays["_meta"]["partition_rows"],
    }
    if args.run_dir:
        atomic_json(Path(args.run_dir) / "preflight.json", out)
    print(json.dumps(out, indent=2))
    return 0


# --------------------------------------------------------------------- tune (val only)
def cmd_tune(args) -> int:
    cfg = load_cfg(args.config)
    backend = resolve_backend(cfg["quantization"]["backend"], allow_local_fallback=args.allow_local_engine)
    run_dir = Path(args.run_dir)
    selected_path = run_dir / "selected_hyperparams.json"
    if selected_path.is_file() and not args.force:
        log.info("Tuning already completed: %s", selected_path)
        return 0

    arrays = load_arrays(_split_dir(cfg), ("train", "validation"), dataset_path=_dataset_path(cfg))
    tr, va = arrays["train"], arrays["validation"]
    seed = int(cfg["tuning"]["seed"])
    val_pgd_sub = _make_val_pgd_sub(arrays, int(cfg["tuning"]["val_pgd_per_class"]), arrays["_meta"]["split_seed"])
    seed_dir = run_dir / "seeds" / f"s{seed}"
    calib = _ensure_calibration(seed_dir, arrays, cfg)

    train_dev = _train_device(cfg)
    log.info("Tuning step 1/3: training seed-%d FP32-Ord (25 epochs, val selection, device=%s)", seed, train_dev)
    ord_res = train_base_model(
        variant="FP32-Ord", seed=seed, train_x=tr["x"], train_y=tr["y"],
        val_x=va["x"], val_y=va["y"], val_pgd_sub=None, cfg=cfg,
        out_dir=seed_dir / "models" / "FP32-Ord", adversarial=False, threads=args.threads, device=train_dev,
    )

    log.info("Tuning step 2/3: AT adv_weight sweep %s on seed-%d validation (device=%s)", cfg["tuning"]["at_adv_weights"], seed, train_dev)
    at_candidates = []
    for aw in cfg["tuning"]["at_adv_weights"]:
        tag = f"FP32-AT_aw{aw:g}"
        cand_dir = run_dir / "tuning" / tag
        res = train_base_model(
            variant=tag, seed=seed, train_x=tr["x"], train_y=tr["y"],
            val_x=va["x"], val_y=va["y"], val_pgd_sub=val_pgd_sub, cfg=cfg,
            out_dir=cand_dir, adversarial=True, adv_weight=float(aw), threads=args.threads, device=train_dev,
        )
        m = _load_fp32(res["best_checkpoint"], cfg["architecture"])
        clean_preds = evaluate_predictions(m, va["x"], batch_size=256)
        clean_m = _score_metrics(va["y"], clean_preds)
        pgd_eval = generate_adversarial_examples(
            m, m, val_pgd_sub["x"], val_pgd_sub["y"], val_pgd_sub["ids"],
            kind="pgd", epsilon=0.10, steps=10, alpha=0.025, restarts=1, random_start=True,
            seed=derived_seed("tune-at-eval", seed, aw), source_type="fp32_direct", batch_size=64,
        )
        pgd_m = _score_metrics(val_pgd_sub["y"], pgd_eval["pred_adv"])
        score = 0.5 * clean_m["macro_f1"] + 0.5 * pgd_m["macro_f1"]
        at_candidates.append({
            "adv_weight": float(aw),
            "best_epoch": res["log"]["best_epoch"],
            "val_clean": clean_m,
            "val_pgd10_eps0.10": pgd_m,
            "balanced_score": score,
            "dir": str(cand_dir),
        })

    best_at = max(at_candidates, key=lambda c: c["balanced_score"])
    at_dest = seed_dir / "models" / "FP32-AT"
    if not (at_dest / "best_val.pt").is_file():
        shutil.copytree(best_at["dir"], at_dest, dirs_exist_ok=True)
    log.info("Selected AT adv_weight=%g (balanced_score=%.4f)", best_at["adv_weight"], best_at["balanced_score"])

    log.info("Tuning step 3/3: QAT (epochs, lr) sweep on seed-%d validation", seed)
    qat_ord_cands = []
    at_qat_cands = []
    ord_ckpt = Path(ord_res["best_checkpoint"])
    at_ckpt = at_dest / "best_val.pt"
    for k in cfg["tuning"]["qat_epochs_grid"]:
        for lr in cfg["tuning"]["qat_lr_grid"]:
            tag_ord = f"QAT-Ord_k{k}_lr{lr:g}"
            q_ord_dir = run_dir / "tuning" / tag_ord
            r_ord = finetune_fp32_or_qat(
                variant=tag_ord, parent_ckpt=ord_ckpt, seed=seed,
                train_x=tr["x"], train_y=tr["y"], val_x=va["x"], val_y=va["y"],
                val_pgd_sub=None, calibration=calib, cfg=cfg, out_dir=q_ord_dir,
                qat=True, adversarial=False, epochs=int(k), lr=float(lr),
                scope="all_linear", backend=backend, threads=args.threads,
            )
            qat_ord_cands.append({
                "epochs": int(k), "lr": float(lr),
                "best_epoch": r_ord["log"]["best_epoch"],
                "val_clean_macro_f1": r_ord["log"]["best_selection_score"],
            })

            tag_at = f"AT-QAT_k{k}_lr{lr:g}"
            q_at_dir = run_dir / "tuning" / tag_at
            r_at = finetune_fp32_or_qat(
                variant=tag_at, parent_ckpt=at_ckpt, seed=seed,
                train_x=tr["x"], train_y=tr["y"], val_x=va["x"], val_y=va["y"],
                val_pgd_sub=val_pgd_sub, calibration=calib, cfg=cfg, out_dir=q_at_dir,
                qat=True, adversarial=True, epochs=int(k), lr=float(lr),
                adv_weight=best_at["adv_weight"], scope="all_linear", backend=backend, threads=args.threads,
            )
            at_qat_cands.append({
                "epochs": int(k), "lr": float(lr),
                "best_epoch": r_at["log"]["best_epoch"],
                "balanced_score": r_at["log"]["best_selection_score"],
            })

    best_qat_ord = max(qat_ord_cands, key=lambda c: c["val_clean_macro_f1"])
    best_at_qat = max(at_qat_cands, key=lambda c: c["balanced_score"])

    selected = {
        "tuning_seed": seed,
        "at_adv_weight": best_at["adv_weight"],
        "qat_ord": {"epochs": best_qat_ord["epochs"], "lr": best_qat_ord["lr"]},
        "at_qat": {"epochs": best_at_qat["epochs"], "lr": best_at_qat["lr"]},
    }
    atomic_json(run_dir / "tuning_summary.json", {
        "at_candidates": at_candidates,
        "qat_ord_candidates": qat_ord_cands,
        "at_qat_candidates": at_qat_cands,
        "selected": selected,
    })
    atomic_json(selected_path, selected)
    log.info("Saved validation-selected hyperparameters: %s", selected)
    return 0


# --------------------------------------------------------------------- train (all seeds)
def _train_base_only(cfg: dict, selected: dict, seed: int, run_dir: Path, threads: int, device: str) -> None:
    arrays = load_arrays(_split_dir(cfg), ("train", "validation"), dataset_path=_dataset_path(cfg))
    tr, va = arrays["train"], arrays["validation"]
    val_pgd_sub = _make_val_pgd_sub(arrays, int(cfg["tuning"]["val_pgd_per_class"]), arrays["_meta"]["split_seed"])
    seed_dir = run_dir / "seeds" / f"s{seed}"
    _ensure_calibration(seed_dir, arrays, cfg)

    log.info("[seed %d] Training FP32-Ord (device=%s)", seed, device)
    train_base_model(
        variant="FP32-Ord", seed=seed, train_x=tr["x"], train_y=tr["y"],
        val_x=va["x"], val_y=va["y"], val_pgd_sub=None, cfg=cfg,
        out_dir=seed_dir / "models" / "FP32-Ord", adversarial=False, threads=threads, device=device,
    )
    log.info("[seed %d] Training FP32-AT (adv_weight=%g, device=%s)", seed, selected["at_adv_weight"], device)
    train_base_model(
        variant="FP32-AT", seed=seed, train_x=tr["x"], train_y=tr["y"],
        val_x=va["x"], val_y=va["y"], val_pgd_sub=val_pgd_sub, cfg=cfg,
        out_dir=seed_dir / "models" / "FP32-AT", adversarial=True,
        adv_weight=float(selected["at_adv_weight"]), threads=threads, device=device,
    )


def _train_seed_worker(cfg: dict, selected: dict, seed: int, run_dir: Path, backend: str, threads: int,
                       device: str = "cpu") -> int:
    arrays = load_arrays(_split_dir(cfg), ("train", "validation"), dataset_path=_dataset_path(cfg))
    tr, va = arrays["train"], arrays["validation"]
    val_pgd_sub = _make_val_pgd_sub(arrays, int(cfg["tuning"]["val_pgd_per_class"]), arrays["_meta"]["split_seed"])
    seed_dir = run_dir / "seeds" / f"s{seed}"
    calib = _ensure_calibration(seed_dir, arrays, cfg)

    log.info("[seed %d] Training FP32-Ord", seed)
    ord_res = train_base_model(
        variant="FP32-Ord", seed=seed, train_x=tr["x"], train_y=tr["y"],
        val_x=va["x"], val_y=va["y"], val_pgd_sub=None, cfg=cfg,
        out_dir=seed_dir / "models" / "FP32-Ord", adversarial=False, threads=threads, device=device,
    )
    ord_ckpt = Path(ord_res["best_checkpoint"])

    log.info("[seed %d] Training FP32-AT (adv_weight=%g)", seed, selected["at_adv_weight"])
    at_res = train_base_model(
        variant="FP32-AT", seed=seed, train_x=tr["x"], train_y=tr["y"],
        val_x=va["x"], val_y=va["y"], val_pgd_sub=val_pgd_sub, cfg=cfg,
        out_dir=seed_dir / "models" / "FP32-AT", adversarial=True,
        adv_weight=float(selected["at_adv_weight"]), threads=threads, device=device,
    )
    at_ckpt = Path(at_res["best_checkpoint"])

    # Layer-wise PTQ ablations
    for name in ("PTQ-Ord-Classifier", "PTQ-Ord-FFN", "PTQ-Ord-Attention", "PTQ-Ord-All"):
        _run_ptq_variant(name, ord_ckpt, calib, seed_dir / "models" / name, cfg, backend)
    for name in ("PTQ-AT-Classifier", "PTQ-AT-FFN", "PTQ-AT-Attention", "PTQ-AT-All"):
        _run_ptq_variant(name, at_ckpt, calib, seed_dir / "models" / name, cfg, backend)

    # Ordinary QAT + matched FP32-FT + FP32-FT->PTQ controls
    q_ord = selected["qat_ord"]
    ord_ft_res = finetune_fp32_or_qat(
        variant="FP32-Ord-FT", parent_ckpt=ord_ckpt, seed=seed,
        train_x=tr["x"], train_y=tr["y"], val_x=va["x"], val_y=va["y"],
        val_pgd_sub=None, calibration=calib, cfg=cfg, out_dir=seed_dir / "models" / "FP32-Ord-FT",
        qat=False, adversarial=False, epochs=int(q_ord["epochs"]), lr=float(q_ord["lr"]), threads=threads,
    )
    _run_ptq_variant("PTQ-Ord-FT", Path(ord_ft_res["artifact"]), calib, seed_dir / "models" / "PTQ-Ord-FT", cfg, backend)
    finetune_fp32_or_qat(
        variant="QAT-Ord", parent_ckpt=ord_ckpt, seed=seed,
        train_x=tr["x"], train_y=tr["y"], val_x=va["x"], val_y=va["y"],
        val_pgd_sub=None, calibration=calib, cfg=cfg, out_dir=seed_dir / "models" / "QAT-Ord",
        qat=True, adversarial=False, epochs=int(q_ord["epochs"]), lr=float(q_ord["lr"]),
        scope="all_linear", backend=backend, threads=threads,
    )

    # Adversarial QAT + matched AT-FP32-FT + AT-FP32-FT->PTQ controls
    q_at = selected["at_qat"]
    at_ft_res = finetune_fp32_or_qat(
        variant="FP32-AT-FT", parent_ckpt=at_ckpt, seed=seed,
        train_x=tr["x"], train_y=tr["y"], val_x=va["x"], val_y=va["y"],
        val_pgd_sub=val_pgd_sub, calibration=calib, cfg=cfg, out_dir=seed_dir / "models" / "FP32-AT-FT",
        qat=False, adversarial=True, epochs=int(q_at["epochs"]), lr=float(q_at["lr"]),
        adv_weight=float(selected["at_adv_weight"]), threads=threads,
    )
    _run_ptq_variant("PTQ-AT-FT", Path(at_ft_res["artifact"]), calib, seed_dir / "models" / "PTQ-AT-FT", cfg, backend)
    finetune_fp32_or_qat(
        variant="AT-QAT", parent_ckpt=at_ckpt, seed=seed,
        train_x=tr["x"], train_y=tr["y"], val_x=va["x"], val_y=va["y"],
        val_pgd_sub=val_pgd_sub, calibration=calib, cfg=cfg, out_dir=seed_dir / "models" / "AT-QAT",
        qat=True, adversarial=True, epochs=int(q_at["epochs"]), lr=float(q_at["lr"]),
        adv_weight=float(selected["at_adv_weight"]), scope="all_linear", backend=backend, threads=threads,
    )
    log.info("[seed %d] All 16 models completed and verified.", seed)
    return seed


def cmd_train(args) -> int:
    cfg = load_cfg(args.config)
    backend = resolve_backend(cfg["quantization"]["backend"], allow_local_fallback=args.allow_local_engine)
    run_dir = Path(args.run_dir)
    selected_path = run_dir / "selected_hyperparams.json"
    if not selected_path.is_file():
        raise RuntimeError(f"Run `tune` first so {selected_path} exists")
    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    seeds = args.seeds or cfg["seeds"]

    train_dev = _train_device(cfg)
    if train_dev == "mps":
        for s in seeds:
            _train_base_only(cfg, selected, int(s), run_dir, args.threads, train_dev)

    if args.workers <= 1 or len(seeds) == 1:
        for s in seeds:
            _train_seed_worker(cfg, selected, int(s), run_dir, backend, args.threads, "cpu")
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_train_seed_worker, cfg, selected, int(s), run_dir, backend, args.threads, "cpu") for s in seeds]
            for fut in as_completed(futs):
                fut.result()
    return 0


# --------------------------------------------------------------------- freeze
def cmd_freeze(args) -> int:
    cfg = load_cfg(args.config)
    run_dir = Path(args.run_dir)
    selected = json.loads((run_dir / "selected_hyperparams.json").read_text(encoding="utf-8"))
    split = json.loads((_split_dir(cfg) / "split_m2.json").read_text(encoding="utf-8"))
    models_hashes = {}
    for seed in cfg["seeds"]:
        sdir = run_dir / "seeds" / f"s{seed}"
        models_hashes[str(seed)] = {}
        for m in ALL_MODELS:
            p = _model_artifact_path(sdir, m)
            if not p.is_file():
                raise FileNotFoundError(f"Missing model artifact before freeze: {p}")
            models_hashes[str(seed)][m] = sha256_file(p)
    freeze_doc = {
        "schema_version": 1,
        "config_sha256": sha256_file(args.config),
        "selected_hyperparams": selected,
        "test_partition_id_sha256": split["id_sha256"]["test"],
        "split_manifest_sha256": split["manifest_sha256"],
        "seeds": cfg["seeds"],
        "models_sha256": models_hashes,
    }
    freeze_path = run_dir / "freeze.json"
    atomic_json(freeze_path, freeze_doc)
    fhash = sha256_file(freeze_path)
    print(f"FREEZE_PATH={freeze_path}")
    print(f"CONFIRM_FREEZE={fhash}")
    return 0


# --------------------------------------------------------------------- test-eval
def _save_pred_bundle(path: Path, res: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        ids=res["ids"],
        y=res["y"],
        pred_clean=res["pred_clean"],
        pred_adv=res["pred_adv"],
        linf=res["linf"],
    )


def _eval_seed_test(cfg: dict, seed: int, run_dir: Path, freeze_path: Path, confirm_freeze: str,
                    backend: str, threads: int) -> int:
    torch.set_num_threads(threads)
    freeze = verify_eval_freeze(freeze_path, confirm_freeze)
    arrays = load_arrays(_split_dir(cfg), ("train", "validation", "test"), purpose="final_test",
                         freeze=freeze, dataset_path=_dataset_path(cfg))
    te = arrays["test"]
    seed_dir = run_dir / "seeds" / f"s{seed}"
    test_dir = seed_dir / "test_eval"
    done_marker = test_dir / "seed_complete.json"
    if done_marker.is_file():
        log.info("[seed %d] test-eval already complete.", seed)
        return seed
    test_dir.mkdir(parents=True, exist_ok=True)

    calib_x = torch.load(seed_dir / "calibration" / "calibration_x.pt", map_location="cpu", weights_only=True)
    arch = cfg["architecture"]
    ev_cfg = cfg["evaluation"]
    bs = int(ev_cfg["batch_size"])

    loaded_models = {}
    bpda_models = {}
    surrogate_models = {}
    clean_preds = {}
    metrics_rows = []
    diag_rows = []

    for mname in ALL_MODELS:
        m, parent = _load_any_model(seed_dir, mname, calib_x, arch)
        loaded_models[mname] = (m, parent)
        preds = evaluate_predictions(m, te["x"], batch_size=256)
        clean_preds[mname] = preds
        np.savez_compressed(test_dir / f"clean_{mname}.npz", ids=te["ids"], y=te["y"], pred=preds)
        cm = _score_metrics(te["y"], preds)
        metrics_rows.append({
            "seed": seed, "model": mname, "kind": MODEL_META[mname]["kind"],
            "scope": MODEL_META[mname]["scope"], "source": "clean",
            "attack": "clean", "epsilon": 0.0, "n": len(te["y"]),
            "clean_accuracy": cm["accuracy"], "accuracy_under_attack": cm["accuracy"],
            "robust_accuracy": cm["accuracy"], "macro_f1": cm["macro_f1"],
            "attack_success_rate": 0.0, "bpda_max_abs_err": None, "seconds": 0.0,
        })
        if MODEL_META[mname]["kind"] == "int8":
            conv = json.loads((seed_dir / "models" / mname / "conversion.json").read_text(encoding="utf-8"))
            bpda_models[mname] = bpda_model(m, conv["requested"], calib_x[:4])
            diag = direct_int8_grad_diagnostic(m, te["x"][:128], te["y"][:128], batch_size=64)
            diag_rows.append({"seed": seed, "model": mname, **diag})

    for sname in ev_cfg["surrogate_models"]:
        m, parent = loaded_models[sname]
        pre_fq = seed_dir / "models" / sname / "preconvert_fakequant.pt"
        if pre_fq.is_file():
            from torch.ao import quantization as aq
            from .quantization import prepare_static
            fq_payload = torch.load(pre_fq, map_location="cpu", weights_only=True)
            surr, _ = prepare_static(parent, MODEL_META[sname]["scope"], calib_x[:2], qat=True, backend=backend)
            surr.load_state_dict(fq_payload["state_dict"], strict=True)
            surr.eval()
            surr.apply(aq.disable_observer)
            surr.apply(aq.enable_fake_quant)
            for p in surr.parameters():
                p.requires_grad_(True)
        else:
            surr, _ = build_surrogate(parent, calib_x, scope=MODEL_META[sname]["scope"], backend=backend)
        surrogate_models[sname] = surr

    # Direct / BPDA attacks on all 16 models (FGSM + PGD-10 across epsilons) on ALL test rows
    cached_x_adv = {}  # (source_key, attack_name, eps) -> {"x_adv": ..., "pred_clean": ...}
    for mname in ALL_MODELS:
        target_m, _ = loaded_models[mname]
        is_int8 = MODEL_META[mname]["kind"] == "int8"
        grad_m = bpda_models[mname] if is_int8 else target_m
        source_type = "bpda_int8" if is_int8 else "fp32_direct"

        for atk_name in ("fgsm", "pgd10"):
            acfg = ev_cfg[atk_name]
            for eps in ev_cfg["epsilons"]:
                unit_npz = test_dir / f"atk_{mname}_{source_type}_{atk_name}_eps{eps:g}.npz"
                alpha = None if acfg["kind"] == "fgsm" else acfg["alpha_fraction"] * eps
                res = generate_adversarial_examples(
                    grad_m, target_m, te["x"], te["y"], te["ids"],
                    kind=acfg["kind"], epsilon=float(eps), steps=int(acfg["steps"]),
                    alpha=alpha, restarts=int(acfg["restarts"]), random_start=bool(acfg["random_start"]),
                    seed=derived_seed("test-atk", seed, mname, source_type, atk_name, eps),
                    source_type=source_type, batch_size=bs, use_checked_pair=is_int8,
                )
                _save_pred_bundle(unit_npz, res)
                adv_f1 = float(_score_metrics(te["y"], res["pred_adv"])["macro_f1"])
                metrics_rows.append({
                    "seed": seed, "model": mname, "kind": MODEL_META[mname]["kind"],
                    "scope": MODEL_META[mname]["scope"], "source": source_type,
                    "attack": atk_name, "epsilon": float(eps), "n": res["summary"]["n"],
                    "clean_accuracy": res["summary"]["clean_accuracy"],
                    "accuracy_under_attack": res["summary"]["accuracy_under_attack"],
                    "robust_accuracy": res["summary"]["robust_accuracy"],
                    "macro_f1": adv_f1,
                    "attack_success_rate": res["summary"]["attack_success_rate"],
                    "bpda_max_abs_err": res["bpda_max_abs_err"],
                    "seconds": res["attack_seconds"],
                })
                if mname in ev_cfg["transfer_sources"]:
                    cached_x_adv[(mname, atk_name, float(eps))] = {
                        "x_adv": res["x_adv"], "pred_clean": res["pred_clean"], "source_type": source_type,
                    }

    # Fake-quant surrogate PGD-10 + FGSM on main all-linear INT8 models
    for sname in ev_cfg["surrogate_models"]:
        target_m, _ = loaded_models[sname]
        surr_m = surrogate_models[sname]
        for atk_name in ("fgsm", "pgd10"):
            acfg = ev_cfg[atk_name]
            for eps in ev_cfg["epsilons"]:
                alpha = None if acfg["kind"] == "fgsm" else acfg["alpha_fraction"] * eps
                res = generate_adversarial_examples(
                    surr_m, target_m, te["x"], te["y"], te["ids"],
                    kind=acfg["kind"], epsilon=float(eps), steps=int(acfg["steps"]),
                    alpha=alpha, restarts=int(acfg["restarts"]), random_start=bool(acfg["random_start"]),
                    seed=derived_seed("test-surr", seed, sname, atk_name, eps),
                    source_type="surrogate_fakequant", batch_size=bs, use_checked_pair=False,
                )
                _save_pred_bundle(test_dir / f"atk_{sname}_surrogate_{atk_name}_eps{eps:g}.npz", res)
                adv_f1 = float(_score_metrics(te["y"], res["pred_adv"])["macro_f1"])
                metrics_rows.append({
                    "seed": seed, "model": sname, "kind": "int8",
                    "scope": MODEL_META[sname]["scope"], "source": "surrogate_fakequant",
                    "attack": atk_name, "epsilon": float(eps), "n": res["summary"]["n"],
                    "clean_accuracy": res["summary"]["clean_accuracy"],
                    "accuracy_under_attack": res["summary"]["accuracy_under_attack"],
                    "robust_accuracy": res["summary"]["robust_accuracy"],
                    "macro_f1": adv_f1,
                    "attack_success_rate": res["summary"]["attack_success_rate"],
                    "bpda_max_abs_err": None, "seconds": res["attack_seconds"],
                })
                src_key = f"{sname}__surrogate"
                if src_key in ev_cfg["transfer_sources"]:
                    cached_x_adv[(src_key, atk_name, float(eps))] = {
                        "x_adv": res["x_adv"], "pred_clean": res["pred_clean"], "source_type": "surrogate_fakequant",
                    }

    # Stronger PGD-20x3 budget check on stratified test subset for core models
    p20 = ev_cfg["pgd20_check"]
    sub_local = stratified_cap(np.arange(len(te["y"])), te["y"], int(p20["per_class_cap"]),
                               derived_seed("test-pgd20-sub", arrays["_meta"]["split_seed"]))
    pgd20_rows = []
    for mname in p20["models"]:
        target_m, _ = loaded_models[mname]
        is_int8 = MODEL_META[mname]["kind"] == "int8"
        grad_m = bpda_models[mname] if is_int8 else target_m
        src_t = "bpda_int8" if is_int8 else "fp32_direct"
        for eps in p20["epsilons"]:
            res = generate_adversarial_examples(
                grad_m, target_m, te["x"][sub_local], te["y"][sub_local], te["ids"][sub_local],
                kind="pgd", epsilon=float(eps), steps=int(p20["steps"]),
                alpha=float(p20["alpha_fraction"]) * float(eps), restarts=int(p20["restarts"]),
                random_start=bool(p20["random_start"]),
                seed=derived_seed("test-pgd20", seed, mname, eps),
                source_type=src_t, batch_size=bs, use_checked_pair=is_int8,
            )
            pgd20_rows.append({
                "seed": seed, "model": mname, "source": src_t, "attack": "pgd20x3",
                "epsilon": float(eps), **res["summary"],
                "macro_f1": float(_score_metrics(te["y"][sub_local], res["pred_adv"])["macro_f1"]),
            })

    # Pure zero-query transferability matrix on full test set
    transfer_rows = []
    for src_key in ev_cfg["transfer_sources"]:
        for atk_name in ("fgsm", "pgd10"):
            for eps in ev_cfg["epsilons"]:
                bundle = cached_x_adv.get((src_key, atk_name, float(eps)))
                if bundle is None:
                    continue
                for tgt in ev_cfg["transfer_targets"]:
                    target_m, _ = loaded_models[tgt]
                    tr_res = evaluate_transfer(
                        bundle["x_adv"], bundle["pred_clean"], target_m, te["x"], te["y"],
                        batch_size=256, target_pred_clean=clean_preds[tgt],
                    )
                    transfer_rows.append({
                        "seed": seed,
                        "source_model": src_key,
                        "source_grad_type": bundle["source_type"],
                        "target_model": tgt,
                        "attack": atk_name,
                        "epsilon": float(eps),
                        "n": tr_res["n"],
                        "target_clean_accuracy": tr_res["target_clean_accuracy"],
                        "target_accuracy_under_attack": tr_res["target_accuracy_under_attack"],
                        "target_robust_accuracy": tr_res["target_robust_accuracy"],
                        "transfer_asr_on_target_clean_correct": tr_res["transfer_asr_on_target_clean_correct"],
                        "transfer_asr_on_mutual_clean_correct": tr_res["transfer_asr_on_mutual_clean_correct"],
                        "mutual_clean_correct_count": tr_res["mutual_clean_correct_count"],
                    })

    atomic_json(test_dir / "metrics.json", metrics_rows)
    atomic_json(test_dir / "transfer.json", transfer_rows)
    atomic_json(test_dir / "pgd20_check.json", pgd20_rows)
    atomic_json(test_dir / "grad_diagnostics.json", diag_rows)
    atomic_json(done_marker, {"seed": seed, "status": "complete", "n_metrics": len(metrics_rows), "n_transfer": len(transfer_rows)})
    log.info("[seed %d] test-eval completed (%d metric rows, %d transfer rows).", seed, len(metrics_rows), len(transfer_rows))
    return seed


def cmd_test_eval(args) -> int:
    cfg = load_cfg(args.config)
    backend = resolve_backend(cfg["quantization"]["backend"], allow_local_fallback=args.allow_local_engine)
    run_dir = Path(args.run_dir)
    freeze_path = Path(args.freeze_file) if args.freeze_file else (run_dir / "freeze.json")
    verify_eval_freeze(freeze_path, args.confirm_freeze)
    seeds = args.seeds or cfg["seeds"]

    if args.workers <= 1 or len(seeds) == 1:
        for s in seeds:
            _eval_seed_test(cfg, int(s), run_dir, freeze_path, args.confirm_freeze, backend, args.threads)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [
                pool.submit(_eval_seed_test, cfg, int(s), run_dir, freeze_path, args.confirm_freeze, backend, args.threads)
                for s in seeds
            ]
            for fut in as_completed(futs):
                fut.result()

    # Efficiency benchmark (validation fixed 256 rows, seed 1 models, single-thread child processes)
    if not args.skip_efficiency:
        eff_cfg = cfg["efficiency"]
        eff_seed = int(eff_cfg["seed"])
        seed_dir = run_dir / "seeds" / f"s{eff_seed}"
        calib_path = seed_dir / "calibration" / "calibration_x.pt"
        arrays = load_arrays(_split_dir(cfg), ("validation",), dataset_path=_dataset_path(cfg))
        specs = {}
        for mname in eff_cfg["models"]:
            meta_spec = MODEL_META[mname]
            art = _model_artifact_path(seed_dir, mname)
            if meta_spec["kind"] == "fp32":
                specs[mname] = {"kind": "fp32", "scope": "none", "checkpoint": str(art), "architecture": cfg["architecture"]}
            else:
                specs[mname] = {
                    "kind": "int8",
                    "scope": meta_spec["scope"],
                    "state": str(art),
                    "float_checkpoint": str(_model_artifact_path(seed_dir, meta_spec["parent"])),
                    "calibration_path": str(calib_path),
                    "architecture": cfg["architecture"],
                }
        run_efficiency_suite(
            specs, arrays["validation"]["x"], arrays["validation"]["ids"], run_dir / "efficiency",
            split_seed=arrays["_meta"]["split_seed"], repetitions=int(eff_cfg["repetitions"]),
            threads=int(eff_cfg["threads"]), count=int(eff_cfg["count"]),
            batch1_warmup=int(eff_cfg["batch1_warmup"]), batch1_timed=int(eff_cfg["batch1_timed"]),
            batch256_warmup=int(eff_cfg["batch256_warmup"]), batch256_timed=int(eff_cfg["batch256_timed"]),
        )
    return 0


# --------------------------------------------------------------------- smoke
def cmd_smoke(args) -> int:
    """Fast end-to-end bounded pipeline verification on tiny stratified subsets (1 epoch, no real claims)."""
    cfg = copy.deepcopy(load_cfg(args.config))
    backend = resolve_backend(cfg["quantization"]["backend"], allow_local_fallback=args.allow_local_engine)
    run_dir = Path(args.run_dir)
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg["seeds"] = [1]
    cfg["training"]["epochs"] = 1
    cfg["training"]["batch_size"] = 64
    cfg["quantization"]["backend"] = backend
    cfg["quantization"]["calibration_per_class"] = 2
    cfg["tuning"]["at_adv_weights"] = [0.5]
    cfg["tuning"]["qat_epochs_grid"] = [1]
    cfg["tuning"]["qat_lr_grid"] = [0.0001]
    cfg["tuning"]["val_pgd_per_class"] = 2
    cfg["evaluation"]["epsilons"] = [0.05]
    cfg["evaluation"]["pgd10"]["steps"] = 2
    cfg["evaluation"]["pgd20_check"]["steps"] = 2
    cfg["evaluation"]["pgd20_check"]["restarts"] = 1
    cfg["evaluation"]["pgd20_check"]["per_class_cap"] = 2
    cfg["evaluation"]["pgd20_check"]["epsilons"] = [0.05]
    cfg["efficiency"]["repetitions"] = 1
    cfg["efficiency"]["count"] = 32
    cfg["efficiency"]["batch1_warmup"] = 2
    cfg["efficiency"]["batch1_timed"] = 5
    cfg["efficiency"]["batch256_warmup"] = 1
    cfg["efficiency"]["batch256_timed"] = 3
    cfg["efficiency"]["models"] = ["FP32-Ord", "PTQ-Ord-Classifier", "PTQ-Ord-All", "QAT-Ord", "FP32-AT", "AT-QAT"]

    # Create tiny subset split in-memory by writing smoke arrays directly via load_arrays + stratified cap
    arrays_full = load_arrays(_split_dir(cfg), ("train", "validation"), dataset_path=_dataset_path(cfg))
    tr_idx = stratified_cap(np.arange(len(arrays_full["train"]["y"])), arrays_full["train"]["y"], 4, 101)
    va_idx = stratified_cap(np.arange(len(arrays_full["validation"]["y"])), arrays_full["validation"]["y"], 2, 102)
    tr_x, tr_y, tr_ids = arrays_full["train"]["x"][tr_idx], arrays_full["train"]["y"][tr_idx], arrays_full["train"]["ids"][tr_idx]
    va_x, va_y, va_ids = arrays_full["validation"]["x"][va_idx], arrays_full["validation"]["y"][va_idx], arrays_full["validation"]["ids"][va_idx]

    seed_dir = run_dir / "seeds" / "s1"
    calib = calibration_subset(tr_x, tr_y, tr_ids, per_class=2, split_seed=20270)
    (seed_dir / "calibration").mkdir(parents=True, exist_ok=True)
    torch.save(calib["x"], seed_dir / "calibration" / "calibration_x.pt")
    val_pgd_sub = {"x": va_x, "y": va_y, "ids": va_ids}

    ord_res = train_base_model(
        variant="FP32-Ord", seed=1, train_x=tr_x, train_y=tr_y, val_x=va_x, val_y=va_y,
        val_pgd_sub=None, cfg=cfg, out_dir=seed_dir / "models" / "FP32-Ord", adversarial=False, threads=1,
    )
    at_res = train_base_model(
        variant="FP32-AT", seed=1, train_x=tr_x, train_y=tr_y, val_x=va_x, val_y=va_y,
        val_pgd_sub=val_pgd_sub, cfg=cfg, out_dir=seed_dir / "models" / "FP32-AT", adversarial=True, adv_weight=0.5, threads=1,
    )
    for name in ("PTQ-Ord-Classifier", "PTQ-Ord-FFN", "PTQ-Ord-Attention", "PTQ-Ord-All"):
        _run_ptq_variant(name, Path(ord_res["best_checkpoint"]), calib, seed_dir / "models" / name, cfg, backend)
    for name in ("PTQ-AT-Classifier", "PTQ-AT-FFN", "PTQ-AT-Attention", "PTQ-AT-All"):
        _run_ptq_variant(name, Path(at_res["best_checkpoint"]), calib, seed_dir / "models" / name, cfg, backend)

    ord_ft = finetune_fp32_or_qat(
        variant="FP32-Ord-FT", parent_ckpt=Path(ord_res["best_checkpoint"]), seed=1,
        train_x=tr_x, train_y=tr_y, val_x=va_x, val_y=va_y, val_pgd_sub=None,
        calibration=calib, cfg=cfg, out_dir=seed_dir / "models" / "FP32-Ord-FT",
        qat=False, adversarial=False, epochs=1, lr=1e-4, threads=1,
    )
    _run_ptq_variant("PTQ-Ord-FT", Path(ord_ft["artifact"]), calib, seed_dir / "models" / "PTQ-Ord-FT", cfg, backend)
    finetune_fp32_or_qat(
        variant="QAT-Ord", parent_ckpt=Path(ord_res["best_checkpoint"]), seed=1,
        train_x=tr_x, train_y=tr_y, val_x=va_x, val_y=va_y, val_pgd_sub=None,
        calibration=calib, cfg=cfg, out_dir=seed_dir / "models" / "QAT-Ord",
        qat=True, adversarial=False, epochs=1, lr=1e-4, scope="all_linear", backend=backend, threads=1,
    )
    at_ft = finetune_fp32_or_qat(
        variant="FP32-AT-FT", parent_ckpt=Path(at_res["best_checkpoint"]), seed=1,
        train_x=tr_x, train_y=tr_y, val_x=va_x, val_y=va_y, val_pgd_sub=val_pgd_sub,
        calibration=calib, cfg=cfg, out_dir=seed_dir / "models" / "FP32-AT-FT",
        qat=False, adversarial=True, epochs=1, lr=1e-4, adv_weight=0.5, threads=1,
    )
    _run_ptq_variant("PTQ-AT-FT", Path(at_ft["artifact"]), calib, seed_dir / "models" / "PTQ-AT-FT", cfg, backend)
    finetune_fp32_or_qat(
        variant="AT-QAT", parent_ckpt=Path(at_res["best_checkpoint"]), seed=1,
        train_x=tr_x, train_y=tr_y, val_x=va_x, val_y=va_y, val_pgd_sub=val_pgd_sub,
        calibration=calib, cfg=cfg, out_dir=seed_dir / "models" / "AT-QAT",
        qat=True, adversarial=True, epochs=1, lr=1e-4, adv_weight=0.5, scope="all_linear", backend=backend, threads=1,
    )
    # Run one efficiency check on smoke models
    eff_specs = {}
    for mname in cfg["efficiency"]["models"]:
        spec = MODEL_META[mname]
        art = _model_artifact_path(seed_dir, mname)
        if spec["kind"] == "fp32":
            eff_specs[mname] = {"kind": "fp32", "scope": "none", "checkpoint": str(art), "architecture": cfg["architecture"]}
        else:
            eff_specs[mname] = {
                "kind": "int8", "scope": spec["scope"], "state": str(art),
                "float_checkpoint": str(_model_artifact_path(seed_dir, spec["parent"])),
                "calibration_path": str(seed_dir / "calibration" / "calibration_x.pt"),
                "architecture": cfg["architecture"],
            }
    run_efficiency_suite(
        eff_specs, va_x, va_ids, run_dir / "efficiency",
        split_seed=20270, repetitions=1, threads=1, count=32,
        batch1_warmup=2, batch1_timed=5, batch256_warmup=1, batch256_timed=3,
    )
    # Smoke attack, BPDA, surrogate, and transfer check on validation subset (never touches test)
    fp32_ord, _ = _load_any_model(seed_dir, "FP32-Ord", calib["x"], cfg["architecture"])
    ptq_all, ptq_parent = _load_any_model(seed_dir, "PTQ-Ord-All", calib["x"], cfg["architecture"])
    conv_ptq = json.loads((seed_dir / "models" / "PTQ-Ord-All" / "conversion.json").read_text(encoding="utf-8"))
    bpda_ptq = bpda_model(ptq_all, conv_ptq["requested"], calib["x"][:4])
    surr_ptq, _ = build_surrogate(ptq_parent, calib["x"], scope="all_linear", backend=backend)
    res_bpda = generate_adversarial_examples(
        bpda_ptq, ptq_all, va_x, va_y, va_ids, kind="pgd", epsilon=0.05, steps=2,
        alpha=0.0125, restarts=1, random_start=True, seed=11, source_type="bpda_int8",
        batch_size=32, use_checked_pair=True,
    )
    res_surr = generate_adversarial_examples(
        surr_ptq, ptq_all, va_x, va_y, va_ids, kind="pgd", epsilon=0.05, steps=2,
        alpha=0.0125, restarts=1, random_start=True, seed=12, source_type="surrogate_fakequant",
        batch_size=32, use_checked_pair=False,
    )
    tr_check = evaluate_transfer(res_bpda["x_adv"], res_bpda["pred_clean"], fp32_ord, va_x, va_y, batch_size=32)
    atomic_json(run_dir / "smoke_checks.json", {
        "bpda_max_abs_err": res_bpda["bpda_max_abs_err"],
        "bpda_summary": res_bpda["summary"],
        "surrogate_summary": res_surr["summary"],
        "transfer_int8_to_fp32_asr": tr_check["transfer_asr_on_target_clean_correct"],
    })
    log.info("Smoke run passed across all 16 model paths, attacks, transfer, and efficiency in %s", run_dir)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Milestone 3 campaign runner")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp):
        sp.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        sp.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "milestone3")
        sp.add_argument("--allow-local-engine", action="store_true", help="Allow qnnpack on ARM64 macOS for tests only")

    sp_pre = sub.add_parser("preflight")
    add_common(sp_pre)

    sp_tune = sub.add_parser("tune")
    add_common(sp_tune)
    sp_tune.add_argument("--threads", type=int, default=2)
    sp_tune.add_argument("--force", action="store_true")

    sp_train = sub.add_parser("train")
    add_common(sp_train)
    sp_train.add_argument("--seeds", type=int, nargs="+")
    sp_train.add_argument("--workers", type=int, default=4)
    sp_train.add_argument("--threads", type=int, default=2)

    sp_frz = sub.add_parser("freeze")
    add_common(sp_frz)

    sp_test = sub.add_parser("test-eval")
    add_common(sp_test)
    sp_test.add_argument("--freeze-file", type=Path)
    sp_test.add_argument("--confirm-freeze", required=True)
    sp_test.add_argument("--seeds", type=int, nargs="+")
    sp_test.add_argument("--workers", type=int, default=4)
    sp_test.add_argument("--threads", type=int, default=1)
    sp_test.add_argument("--skip-efficiency", action="store_true")

    sp_smoke = sub.add_parser("smoke")
    add_common(sp_smoke)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "preflight":
        return cmd_preflight(args)
    if args.cmd == "tune":
        return cmd_tune(args)
    if args.cmd == "train":
        return cmd_train(args)
    if args.cmd == "freeze":
        return cmd_freeze(args)
    if args.cmd == "test-eval":
        return cmd_test_eval(args)
    if args.cmd == "smoke":
        return cmd_smoke(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
