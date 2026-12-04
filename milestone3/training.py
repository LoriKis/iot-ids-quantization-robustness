"""Milestone 3 training, validation-based selection, and QAT / matched fine-tuning loops."""
from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.ao import quantization as aq

from .attacks import RowTiedModel, checked_attack, evaluate_predictions, generate_adversarial_examples
from .common import (atomic_json, atomic_torch, build_optimizer, derived_seed, epoch_batches,
                     make_model, model_state_hash, seed_everything)
from .quantization import bpda_model, prepare_static, save_quantized, verify_converted


def _score_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(range(27)), average="macro", zero_division=0)),
        "n_predicted_classes": int(len(np.unique(y_pred))),
    }


def _eval_validation(model, val_x, val_y, *, pgd_sub_x=None, pgd_sub_y=None, pgd_sub_ids=None,
                     adv_cfg: dict | None = None, seed: int = 1, epoch: int = 0) -> dict:
    dev = next(model.parameters()).device
    vx_t = torch.as_tensor(val_x, dtype=torch.float32, device=dev)
    row_m = RowTiedModel(model).eval()
    preds_list = []
    with torch.inference_mode():
        for start in range(0, len(vx_t), 256):
            preds_list.append(row_m(vx_t[start : start + 256])["logits"].argmax(1).cpu().numpy())
    preds = np.concatenate(preds_list)
    res = {"clean": _score_metrics(val_y, preds)}
    if pgd_sub_x is not None and adv_cfg is not None:
        pgd = generate_adversarial_examples(
            model, model,
            torch.as_tensor(pgd_sub_x, dtype=torch.float32, device=dev),
            pgd_sub_y, pgd_sub_ids,
            kind="pgd", epsilon=adv_cfg["epsilon"], steps=adv_cfg["steps"],
            alpha=adv_cfg["alpha"], restarts=adv_cfg["restarts"],
            random_start=adv_cfg["random_start"],
            seed=derived_seed("val-sel-pgd", seed, epoch),
            source_type="fp32_direct", batch_size=64,
        )
        pgd_metrics = _score_metrics(pgd_sub_y, pgd["pred_adv"])
        res["val_pgd_sub"] = pgd_metrics
        res["selection_score"] = 0.5 * res["clean"]["macro_f1"] + 0.5 * pgd_metrics["macro_f1"]
    else:
        res["selection_score"] = res["clean"]["macro_f1"]
    return res


def train_base_model(
    *,
    variant: str,
    seed: int,
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    val_pgd_sub: dict | None,
    cfg: dict,
    out_dir: Path,
    adversarial: bool,
    adv_weight: float | None = None,
    threads: int = 2,
    device: str = "cpu",
) -> dict:
    """Train FP32-Ord or FP32-AT from paired random initialization with per-epoch resume and validation selection."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best_val.pt"
    final_path = out_dir / "final_epoch.pt"
    log_path = out_dir / "train_log.json"
    ckpt_path = out_dir / "resume_ckpt.pt"

    if best_path.is_file() and log_path.is_file():
        return {"best_checkpoint": best_path, "log": json.loads(log_path.read_text(encoding="utf-8"))}

    tcfg = cfg["training"]
    arch = cfg["architecture"]
    seq_len = cfg["sequence"]["length"]
    noise_std = cfg["sequence"]["train_noise_std"]
    epochs = int(tcfg["epochs"])
    batch_size = int(tcfg["batch_size"])
    adv = dict(cfg["adversarial"])
    if adv_weight is not None:
        adv["adversarial_weight"] = float(adv_weight)
        adv["clean_weight"] = float(1.0 - adv_weight)

    dev = torch.device(device)
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        seed_everything(seed)
        model = make_model(arch).cpu()
        init_hash = model_state_hash(model)
        model = model.to(dev)
        opt = build_optimizer(
            model,
            lr=tcfg["lr"],
            weight_decay=tcfg["weight_decay"],
            betas=tuple(tcfg["betas"]),
            eps=tcfg["eps"],
        )

        Xt = torch.from_numpy(np.ascontiguousarray(train_x, dtype=np.float32))
        yt = torch.from_numpy(np.asarray(train_y, dtype=np.int64))
        start_ep = 0
        history = []
        best_score = -1.0
        best_epoch = -1
        best_state = None
        prior_wall = 0.0

        if ckpt_path.is_file():
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if payload["init_state_hash"] != init_hash or payload["seed"] != seed:
                raise RuntimeError(f"{variant} resume checkpoint mismatch")
            model.load_state_dict({k: v.to(dev) for k, v in payload["model_state"].items()})
            opt.load_state_dict(payload["optimizer_state"])
            start_ep = int(payload["epoch_done"])
            history = list(payload["history"])
            best_score = float(payload["best_score"])
            best_epoch = int(payload["best_epoch"])
            best_state = payload["best_state"]
            prior_wall = float(payload["wall_seconds"])
            torch.set_rng_state(payload["rng_torch"].to("cpu", torch.uint8))
            np.random.set_state(payload["rng_numpy"])
            random.setstate(payload["rng_python"])

        started = time.perf_counter()
        attack_model = RowTiedModel(model)
        for ep in range(start_ep, epochs):
            model.train()
            g = torch.Generator(device="cpu").manual_seed(derived_seed("shuffle", seed, ep))
            perm = torch.randperm(len(Xt), generator=g)
            batches = epoch_batches(len(Xt), batch_size, perm)
            total_loss = 0.0
            for b, idx in enumerate(batches):
                ng = torch.Generator(device="cpu").manual_seed(derived_seed("noise", seed, ep, b))
                rows = Xt[idx].to(dev)
                yb = yt[idx].to(dev)
                noise = (torch.randn((len(idx), seq_len, rows.shape[1]), generator=ng, dtype=torch.float32) * noise_std).to(dev)
                seq_clean = rows[:, None, :].expand(-1, seq_len, -1) + noise
                if adversarial:
                    x_adv = checked_attack(
                        attack_model, rows, yb,
                        kind=adv["kind"], epsilon=adv["epsilon"], steps=adv["steps"],
                        alpha=adv["alpha"], restarts=adv["restarts"], random_start=adv["random_start"],
                        seed=derived_seed("atk-train", seed, ep, b),
                    )
                    seq_adv = x_adv[:, None, :].expand(-1, seq_len, -1) + noise
                    opt.zero_grad()
                    loss_c = F.cross_entropy(model(seq_clean)["logits"], yb)
                    loss_a = F.cross_entropy(model(seq_adv)["logits"], yb)
                    loss = adv["clean_weight"] * loss_c + adv["adversarial_weight"] * loss_a
                else:
                    opt.zero_grad()
                    loss = F.cross_entropy(model(seq_clean)["logits"], yb)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at epoch {ep + 1}")
                loss.backward()
                opt.step()
                total_loss += float(loss.item()) * len(idx)

            eval_pgd = adversarial and (
                val_pgd_sub is not None and (ep + 1 == epochs or (ep + 1) % 5 == 0 or ep + 1 >= epochs - 4)
            )
            val_metrics = _eval_validation(
                model, val_x, val_y,
                pgd_sub_x=val_pgd_sub["x"] if eval_pgd else None,
                pgd_sub_y=val_pgd_sub["y"] if eval_pgd else None,
                pgd_sub_ids=val_pgd_sub["ids"] if eval_pgd else None,
                adv_cfg=adv if eval_pgd else None,
                seed=seed, epoch=ep + 1,
            )
            ep_rec = {
                "epoch": ep + 1,
                "train_loss": total_loss / len(Xt),
                **val_metrics,
            }
            history.append(ep_rec)

            # For AT, select only among epochs where PGD validation was measured
            eligible = (not adversarial) or eval_pgd
            if eligible and val_metrics["selection_score"] > best_score:
                best_score = val_metrics["selection_score"]
                best_epoch = ep + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            atomic_torch(ckpt_path, {
                "epoch_done": ep + 1,
                "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "optimizer_state": opt.state_dict(),
                "history": history,
                "best_score": best_score,
                "best_epoch": best_epoch,
                "best_state": best_state,
                "init_state_hash": init_hash,
                "seed": seed,
                "wall_seconds": prior_wall + (time.perf_counter() - started),
                "rng_torch": torch.get_rng_state(),
                "rng_numpy": np.random.get_state(),
                "rng_python": random.getstate(),
            })

        total_wall = prior_wall + (time.perf_counter() - started)
        final_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        atomic_torch(final_path, {
            "state_dict": final_state, "epoch": epochs, "architecture": arch, "seed": seed, "variant": variant,
        })
        atomic_torch(best_path, {
            "state_dict": best_state, "epoch": best_epoch, "architecture": arch, "seed": seed, "variant": variant,
        })
        log = {
            "variant": variant,
            "seed": seed,
            "device": device,
            "adversarial": adversarial,
            "adv_weight": adv["adversarial_weight"] if adversarial else 0.0,
            "epochs": epochs,
            "best_epoch": best_epoch,
            "best_selection_score": best_score,
            "init_state_hash": init_hash,
            "wall_clock_seconds": total_wall,
            "history": history,
        }
        atomic_json(log_path, log)
        return {"best_checkpoint": best_path, "log": log}
    finally:
        torch.set_num_threads(prev_threads)


def _set_observers(model, enabled: bool) -> None:
    model.apply(aq.enable_observer if enabled else aq.disable_observer)


def finetune_fp32_or_qat(
    *,
    variant: str,
    parent_ckpt: Path,
    seed: int,
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    val_pgd_sub: dict | None,
    calibration: dict,
    cfg: dict,
    out_dir: Path,
    qat: bool,
    adversarial: bool,
    epochs: int,
    lr: float,
    adv_weight: float = 0.5,
    scope: str = "all_linear",
    backend: str = "fbgemm",
    threads: int = 2,
) -> dict:
    """Matched FP32-FT or QAT-FT (ordinary or adversarial) with validation selection on converted INT8 / FP32."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.json"
    done_file = out_dir / ("state.pt" if qat else "checkpoint.pt")
    if done_file.is_file() and log_path.is_file():
        return {"artifact": done_file, "log": json.loads(log_path.read_text(encoding="utf-8"))}

    arch = cfg["architecture"]
    seq_len = cfg["sequence"]["length"]
    noise_std = cfg["sequence"]["train_noise_std"]
    batch_size = int(cfg["training"]["batch_size"])
    wd = float(cfg["training"]["weight_decay"])
    adv = dict(cfg["adversarial"])
    adv["adversarial_weight"] = float(adv_weight)
    adv["clean_weight"] = float(1.0 - adv_weight)

    payload = torch.load(parent_ckpt, map_location="cpu", weights_only=True)
    parent = make_model(arch).cpu()
    parent.load_state_dict(payload["state_dict"], strict=True)
    parent.eval()

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        seed_everything(derived_seed("ft", variant, seed))
        if qat:
            model, q_names = prepare_static(parent, scope, calibration["x"][:2], qat=True, backend=backend)
            # Initialize MovingAverageMinMaxObservers from calibration rows so batch-0 observer_enabled=0 is valid
            model.eval()
            model.apply(aq.enable_observer)
            model.apply(aq.enable_fake_quant)
            with torch.no_grad():
                for cb in calibration["x"].split(32):
                    model(cb)
        else:
            model = copy.deepcopy(parent).cpu()
            q_names = []
        opt = build_optimizer(model, lr=lr, weight_decay=wd)

        Xt = torch.from_numpy(np.ascontiguousarray(train_x, dtype=np.float32))
        yt = torch.from_numpy(np.asarray(train_y, dtype=np.int64))
        history = []
        best_score = -1.0
        best_epoch = -1
        best_state = None
        started = time.perf_counter()

        for ep in range(epochs):
            model.train()
            if qat:
                _set_observers(model, True)
            g = torch.Generator(device="cpu").manual_seed(derived_seed("ft-shuffle", variant, seed, ep))
            perm = torch.randperm(len(Xt), generator=g)
            batches = epoch_batches(len(Xt), batch_size, perm)
            total_loss = 0.0
            for b, idx in enumerate(batches):
                ng = torch.Generator(device="cpu").manual_seed(derived_seed("ft-noise", variant, seed, ep, b))
                rows, yb = Xt[idx], yt[idx]
                noise = torch.randn((len(idx), seq_len, rows.shape[1]), generator=ng, dtype=torch.float32) * noise_std
                seq_clean = rows[:, None, :].expand(-1, seq_len, -1) + noise
                if adversarial:
                    # Freeze observers during inner PGD generation so candidate probes do not corrupt QAT stats
                    if qat:
                        _set_observers(model, False)
                    attack_model = RowTiedModel(model)
                    x_adv = checked_attack(
                        attack_model, rows, yb,
                        kind=adv["kind"], epsilon=adv["epsilon"], steps=adv["steps"],
                        alpha=adv["alpha"], restarts=adv["restarts"], random_start=adv["random_start"],
                        seed=derived_seed("ft-atk", variant, seed, ep, b),
                    )
                    model.train()
                    if qat:
                        _set_observers(model, True)
                    seq_adv = x_adv[:, None, :].expand(-1, seq_len, -1) + noise
                    opt.zero_grad()
                    loss = (
                        adv["clean_weight"] * F.cross_entropy(model(seq_clean)["logits"], yb)
                        + adv["adversarial_weight"] * F.cross_entropy(model(seq_adv)["logits"], yb)
                    )
                else:
                    opt.zero_grad()
                    loss = F.cross_entropy(model(seq_clean)["logits"], yb)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite {variant} loss at epoch {ep + 1}")
                loss.backward()
                opt.step()
                total_loss += float(loss.item()) * len(idx)

            # Evaluate validation (for QAT, convert a deepcopy to real INT8 for true selection!)
            if qat:
                snap = copy.deepcopy(model).cpu().eval()
                _set_observers(snap, False)
                aq.convert(snap, inplace=True)
                val_preds = evaluate_predictions(snap, val_x, batch_size=256)
                val_clean = _score_metrics(val_y, val_preds)
                val_rec = {"clean": val_clean}
                if adversarial and val_pgd_sub is not None:
                    bpda_snap = bpda_model(snap, q_names, calibration["x"][:4])
                    pgd = generate_adversarial_examples(
                        bpda_snap, snap, val_pgd_sub["x"], val_pgd_sub["y"], val_pgd_sub["ids"],
                        kind="pgd", epsilon=adv["epsilon"], steps=adv["steps"], alpha=adv["alpha"],
                        restarts=adv["restarts"], random_start=adv["random_start"],
                        seed=derived_seed("val-qat-pgd", variant, seed, ep + 1),
                        source_type="bpda_int8", batch_size=64, use_checked_pair=True,
                    )
                    pgd_m = _score_metrics(val_pgd_sub["y"], pgd["pred_adv"])
                    val_rec["val_pgd_sub"] = pgd_m
                    val_rec["selection_score"] = 0.5 * val_clean["macro_f1"] + 0.5 * pgd_m["macro_f1"]
                else:
                    val_rec["selection_score"] = val_clean["macro_f1"]
            else:
                val_rec = _eval_validation(
                    model, val_x, val_y,
                    pgd_sub_x=val_pgd_sub["x"] if (adversarial and val_pgd_sub is not None) else None,
                    pgd_sub_y=val_pgd_sub["y"] if (adversarial and val_pgd_sub is not None) else None,
                    pgd_sub_ids=val_pgd_sub["ids"] if (adversarial and val_pgd_sub is not None) else None,
                    adv_cfg=adv if adversarial else None,
                    seed=seed, epoch=ep + 1,
                )

            history.append({"epoch": ep + 1, "train_loss": total_loss / len(Xt), **val_rec})
            if val_rec["selection_score"] > best_score:
                best_score = val_rec["selection_score"]
                best_epoch = ep + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        wall = time.perf_counter() - started
        model.load_state_dict(best_state, strict=True)
        model.eval()
        if qat:
            _set_observers(model, False)
            atomic_torch(out_dir / "preconvert_fakequant.pt", {
                "state_dict": model.state_dict(),
                "epoch": best_epoch,
                "architecture": arch,
                "seed": seed,
                "variant": variant,
                "scope": scope,
                "backend": backend,
            })
            aq.convert(model, inplace=True)
            structure = verify_converted(
                model, q_names, scope=scope, backend=backend, float_model=parent, example=calibration["x"][:4]
            )
            from .quantization import parameter_counts
            meta = {
                "scope": scope,
                "mode": "qat_static",
                "backend": backend,
                "requested": q_names,
                "parameter_counts": parameter_counts(parent, q_names),
                "structure": structure,
                "float_state_hash": model_state_hash(parent),
                "int8_state_hash": model_state_hash(model),
                "calibration_n": calibration["n"],
                "calibration_id_sha256": calibration["id_sha256"],
            }
            save_quantized(out_dir, model, meta, arch, calibration["x"], parent)
        else:
            atomic_torch(done_file, {
                "state_dict": model.state_dict(),
                "epoch": best_epoch,
                "architecture": arch,
                "seed": seed,
                "variant": variant,
            })

        log = {
            "variant": variant,
            "seed": seed,
            "qat": qat,
            "adversarial": adversarial,
            "epochs": epochs,
            "best_epoch": best_epoch,
            "best_selection_score": best_score,
            "lr": lr,
            "adv_weight": adv_weight if adversarial else 0.0,
            "wall_clock_seconds": wall,
            "history": history,
        }
        atomic_json(log_path, log)
        return {"artifact": done_file, "log": log}
    finally:
        torch.set_num_threads(prev_threads)
