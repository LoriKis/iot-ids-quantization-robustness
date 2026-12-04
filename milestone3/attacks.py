"""Milestone 3 feature-space adversarial attacks, BPDA exact-forward verification, fake-quant surrogates, and transfer."""
from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.ao import quantization as aq

from .common import atomic_json, derived_seed, model_state_hash
from .data import id_hash
from .quantization import prepare_static

SEQUENCE_LENGTH = 50
BUDGET_TOLERANCE = 2e-6


class AttackInvariantError(RuntimeError):
    def __init__(self, check_name: str, message: str = ""):
        super().__init__(f"{check_name}: {message}" if message else check_name)
        self.check_name = check_name


class RowTiedModel(nn.Module):
    """Maps (B, 39) rows -> repeated (B, 50, 39) sequence -> {'logits': ...}."""

    def __init__(self, model: nn.Module, length: int = SEQUENCE_LENGTH):
        super().__init__()
        self.model = model
        self.length = length

    def forward(self, x: torch.Tensor) -> dict:
        if x.dim() != 2:
            raise ValueError(f"RowTiedModel expects (B, F), got {tuple(x.shape)}")
        seq = x.unsqueeze(1).repeat(1, self.length, 1)
        return {"logits": self.model(seq)["logits"]}


def feasible_bounds(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.zeros_like(x), torch.ones_like(x)


def feasible_interval(x: torch.Tensor, epsilon: float) -> tuple[torch.Tensor, torch.Tensor]:
    zeros, ones = feasible_bounds(x)
    return torch.maximum(x - epsilon, torch.minimum(zeros, x)), torch.minimum(x + epsilon, torch.maximum(ones, x))


def _logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    out = model(x)
    logits = out["logits"] if isinstance(out, dict) else out
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Non-finite model logits")
    return logits


def attack(model: nn.Module, x: torch.Tensor, y: torch.Tensor, *, kind: str, epsilon: float,
           steps: int = 10, alpha: float | None = None, restarts: int = 1, random_start: bool = True,
           lower: torch.Tensor | None = None, upper: torch.Tensor | None = None,
           seed: int = 0, selector=None) -> torch.Tensor:
    """Untargeted L-inf FGSM/PGD with strongest-candidate retention (includes FGSM candidate in PGD)."""
    if kind not in ("fgsm", "pgd") or epsilon < 0 or steps < 1 or restarts < 1:
        raise ValueError("Invalid attack configuration")
    x = x.detach()
    if epsilon == 0:
        return x.clone()
    modes = [(m, m.training) for m in model.modules()]
    model.eval()
    lo, hi = x - epsilon, x + epsilon
    if lower is not None:
        lo = torch.maximum(lo, torch.minimum(lower, x))
        hi = torch.minimum(hi, torch.maximum(upper, x))
    alpha_val = epsilon if kind == "fgsm" else (alpha if alpha is not None else epsilon / 4)
    nsteps = 1 if kind == "fgsm" else steps
    nr = 1 if kind == "fgsm" else restarts
    generator = torch.Generator(device=x.device).manual_seed(seed)

    def score(point: torch.Tensor) -> torch.Tensor:
        if selector is None:
            return _logits(model, point)
        out = selector(point)
        if not torch.isfinite(out).all():
            raise FloatingPointError("Non-finite selector logits")
        return out

    try:
        with torch.no_grad():
            original = score(x)
            best_loss = F.cross_entropy(original, y, reduction="none")
            best_wrong = original.argmax(1).ne(y)
        best = x.clone()

        def consider(candidate: torch.Tensor) -> None:
            nonlocal best_loss, best_wrong, best
            with torch.no_grad():
                out = score(candidate)
                loss = F.cross_entropy(out, y, reduction="none")
                wrong = out.argmax(1).ne(y)
                take = (wrong & ~best_wrong) | ((wrong == best_wrong) & (loss > best_loss))
                best[take] = candidate[take]
                best_loss[take] = loss[take]
                best_wrong[take] = wrong[take]

        def gradient(point: torch.Tensor) -> torch.Tensor:
            with torch.enable_grad():
                pt = point.detach().requires_grad_(True)
                loss = F.cross_entropy(_logits(model, pt), y)
                grad = torch.autograd.grad(loss, pt, only_inputs=True)[0]
            if not torch.isfinite(grad).all():
                raise FloatingPointError("Non-finite input gradient")
            return grad

        initial_grad = gradient(x)
        consider(torch.clamp(x + epsilon * initial_grad.sign(), lo, hi))
        for _ in range(nr):
            if kind == "pgd" and random_start:
                point = torch.clamp(x + (torch.rand(x.shape, generator=generator, device=x.device) * 2 - 1) * epsilon, lo, hi)
            else:
                point = x.clone()
            consider(point)
            for _ in range(nsteps):
                g = gradient(point)
                point = torch.clamp(point + alpha_val * g.sign(), lo, hi).detach()
                consider(point)

        if not torch.isfinite(best).all() or float((best - x).abs().max()) > epsilon + BUDGET_TOLERANCE:
            raise AssertionError("Attack budget or finiteness violation")
        return best.detach()
    finally:
        for module, was_training in modes:
            module.training = was_training


def _grad_snapshot(model: nn.Module):
    return [None if p.grad is None else p.grad.detach().clone() for p in model.parameters()]


def _grads_equal(model: nn.Module, snapshot) -> bool:
    for p, old in zip(model.parameters(), snapshot):
        if (p.grad is None) != (old is None):
            return False
        if old is not None and not torch.equal(p.grad, old):
            return False
    return True


def checked_attack(model: nn.Module, x: torch.Tensor, y: torch.Tensor, *, kind: str, epsilon: float,
                   steps: int = 10, alpha: float | None = None, restarts: int = 1,
                   random_start: bool = True, seed: int = 0, selector=None,
                   report: dict | None = None) -> torch.Tensor:
    """Run attack() with full pre/post-invariants (mode, L-inf budget, feasible set, unchanged weights & grads)."""
    report = {} if report is None else report
    if not torch.isfinite(x).all():
        raise AttackInvariantError("finite_inputs", "non-finite input")
    modes = [(m, m.training) for m in model.modules()]
    hash_before = model_state_hash(model)
    grads_before = _grad_snapshot(model)
    labels_before = y.detach().clone()
    seen_training = []
    hook = model.register_forward_pre_hook(
        lambda module, args: seen_training.append(any(m.training for m in module.modules()))
    )
    try:
        lower, upper = feasible_bounds(x)
        x_adv = attack(
            model, x, y, kind=kind, epsilon=epsilon, steps=steps, alpha=alpha,
            restarts=restarts, random_start=random_start, lower=lower, upper=upper,
            seed=seed, selector=selector,
        )
    except FloatingPointError as error:
        msg = str(error).lower()
        name = "finite_gradients" if "gradient" in msg else "finite_logits"
        raise AttackInvariantError(name, str(error)) from error
    finally:
        hook.remove()

    if any(seen_training):
        raise AttackInvariantError("mode_during_attack", "model entered train() mode during attack")
    if any(m.training != was for m, was in modes):
        raise AttackInvariantError("mode_restored", "module modes were not restored after attack")
    if x_adv.shape != x.shape or not torch.isfinite(x_adv).all():
        raise AttackInvariantError("finite_inputs", "adversarial output invalid or non-finite")
    if float((x_adv - x).abs().max()) > epsilon + BUDGET_TOLERANCE:
        raise AttackInvariantError("linf_budget", f"|x_adv - x|_inf > {epsilon}")
    lo_int, hi_int = feasible_interval(x, epsilon)
    if bool((x_adv < lo_int - BUDGET_TOLERANCE).any() or (x_adv > hi_int + BUDGET_TOLERANCE).any()):
        raise AttackInvariantError("feasible_set", "adversarial output left feasible interval")
    if model_state_hash(model) != hash_before:
        raise AttackInvariantError("weights_unchanged", "model weights changed during attack")
    if not _grads_equal(model, grads_before):
        raise AttackInvariantError("no_parameter_grad", "parameter .grad changed during attack")
    if not torch.equal(labels_before, y):
        raise AttackInvariantError("labels_unchanged", "labels changed during attack")

    report.update({
        "finite_inputs": True,
        "finite_logits": True,
        "finite_gradients": True,
        "mode_during_attack": True,
        "mode_restored": True,
        "linf_budget": True,
        "feasible_set": True,
        "weights_unchanged": True,
        "no_parameter_grad": True,
        "labels_unchanged": True,
    })
    return x_adv


class CheckedPair:
    """Selector for BPDA: scores candidates on the real INT8 model and checks 0.0 forward diff vs BPDA model."""

    def __init__(self, bpda_row_model: nn.Module, int8_row_model: nn.Module):
        self.bpda = bpda_row_model
        self.int8 = int8_row_model
        self.max_abs_err = 0.0
        self.n_selector_calls = 0

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.n_selector_calls += 1
        with torch.no_grad():
            a = _logits(self.int8, x)
            b = _logits(self.bpda, x)
            err = float((a - b).abs().max())
        self.max_abs_err = float("inf") if not math.isfinite(err) else max(self.max_abs_err, err)
        return a


def build_surrogate(parent: nn.Module, calibration_x: torch.Tensor, *, scope: str = "all_linear",
                    backend: str = "fbgemm", batch_size: int = 32) -> tuple[nn.Module, list[str]]:
    """Fake-quantized calibrated surrogate of `parent` for `scope`, keeping Dropout in eval() and RNG unchanged."""
    rng_before = torch.get_rng_state().clone()
    surrogate, names = prepare_static(parent, scope, calibration_x[:2], qat=True, backend=backend)
    torch.set_rng_state(rng_before)
    surrogate.eval()
    surrogate.apply(aq.enable_observer)
    surrogate.apply(aq.enable_fake_quant)
    violations = []
    handles = [
        m.register_forward_pre_hook(lambda module, args: violations.append(module.training))
        for m in surrogate.modules()
        if isinstance(m, nn.modules.dropout._DropoutNd)
    ]
    try:
        with torch.no_grad():
            for batch in calibration_x.split(batch_size):
                surrogate(batch)
    finally:
        for h in handles:
            h.remove()
    surrogate.apply(aq.disable_observer)
    surrogate.eval()
    if any(violations):
        raise RuntimeError("Dropout was in train() mode while calibrating fake-quant surrogate")
    if not torch.equal(rng_before, torch.get_rng_state()):
        raise RuntimeError("Global torch RNG changed while building fake-quant surrogate")
    for p in surrogate.parameters():
        p.requires_grad_(True)
    return surrogate, names


def direct_int8_grad_diagnostic(int8_model: nn.Module, x: np.ndarray | torch.Tensor,
                                y: np.ndarray | torch.Tensor, batch_size: int = 64) -> dict:
    """Verify why direct autograd through quantized kernels cannot produce usable gradients."""
    model = RowTiedModel(int8_model).eval()
    dev = next((p.device for p in int8_model.parameters()), torch.device("cpu"))
    xt = torch.as_tensor(x, dtype=torch.float32, device=dev)
    yt = torch.as_tensor(np.asarray(y), dtype=torch.long, device=dev)
    n = len(xt)
    undefined = zero = nonfinite = 0
    first_error = None
    for start in range(0, n, batch_size):
        xb = xt[start : start + batch_size].detach().clone().requires_grad_(True)
        yb = yt[start : start + batch_size]
        loss = F.cross_entropy(model(xb)["logits"], yb)
        try:
            grad = torch.autograd.grad(loss, xb)[0]
        except RuntimeError as error:
            undefined += len(xb)
            first_error = first_error or f"{type(error).__name__}: {error}"
            continue
        finite = torch.isfinite(grad).flatten(1).all(1)
        nonfinite += int((~finite).sum())
        zero += int((finite & grad.flatten(1).eq(0).all(1)).sum())
    bad = undefined + zero + nonfinite
    return {
        "n": n,
        "undefined_gradient_examples": undefined,
        "zero_gradient_examples": zero,
        "nonfinite_gradient_examples": nonfinite,
        "undefined_or_zero_fraction": bad / n if n else None,
        "first_error": first_error,
        "usable": bad == 0,
    }


def generate_adversarial_examples(
    grad_model: nn.Module,
    target_model: nn.Module,
    x: np.ndarray | torch.Tensor,
    y: np.ndarray | torch.Tensor,
    ids: np.ndarray,
    *,
    kind: str,
    epsilon: float,
    steps: int,
    alpha: float | None,
    restarts: int,
    random_start: bool,
    seed: int,
    source_type: str,
    batch_size: int = 64,
    use_checked_pair: bool = False,
) -> dict:
    """Generate adversarial examples using `grad_model`, evaluate on `target_model`, and return x_adv + predictions."""
    dev = next((p.device for p in target_model.parameters()), torch.device("cpu"))
    xt = torch.as_tensor(x, dtype=torch.float32, device=dev)
    yt = torch.as_tensor(np.asarray(y), dtype=torch.long, device=dev)
    grad_row = RowTiedModel(grad_model).eval()
    target_row = RowTiedModel(target_model).eval()
    selector = CheckedPair(grad_row, target_row) if (use_checked_pair and epsilon > 0) else None

    adv_batches = []
    pred_clean = []
    pred_adv = []
    linf_vals = []
    t0 = time.perf_counter()
    for b, start in enumerate(range(0, len(xt), batch_size)):
        xb = xt[start : start + batch_size]
        yb = yt[start : start + batch_size]
        with torch.no_grad():
            clean_logits = _logits(target_row, xb)
        x_adv = checked_attack(
            grad_row, xb, yb,
            kind=kind, epsilon=epsilon, steps=steps, alpha=alpha,
            restarts=restarts, random_start=random_start,
            seed=derived_seed("m3-atk", seed, b), selector=selector,
        )
        with torch.no_grad():
            adv_logits = _logits(target_row, x_adv)
        if epsilon == 0 and (not torch.equal(x_adv, xb) or not torch.equal(clean_logits.argmax(1), adv_logits.argmax(1))):
            raise AttackInvariantError("epsilon_zero_identity", "eps=0 predictions or inputs differ")
        adv_batches.append(x_adv.cpu())
        pred_clean.append(clean_logits.argmax(1).cpu())
        pred_adv.append(adv_logits.argmax(1).cpu())
        linf_vals.append((x_adv - xb).abs().amax(1).cpu())
    elapsed = time.perf_counter() - t0

    if use_checked_pair and selector is not None and selector.max_abs_err != 0.0:
        raise AttackInvariantError("bpda_forward_exact", f"BPDA forward max_abs_err={selector.max_abs_err}")

    x_adv_all = torch.cat(adv_batches, dim=0)
    pc = torch.cat(pred_clean, dim=0).numpy()
    pa = torch.cat(pred_adv, dim=0).numpy()
    y_np = yt.cpu().numpy()
    clean_ok = pc == y_np
    adv_ok = pa == y_np
    robust_ok = clean_ok & adv_ok
    return {
        "x_adv": x_adv_all,
        "ids": np.asarray(ids),
        "y": y_np,
        "pred_clean": pc,
        "pred_adv": pa,
        "linf": torch.cat(linf_vals, dim=0).numpy(),
        "source_type": source_type,
        "id_sha256": id_hash(ids),
        "attack_seconds": elapsed,
        "bpda_max_abs_err": selector.max_abs_err if selector is not None else None,
        "summary": {
            "n": int(len(y_np)),
            "clean_accuracy": float(clean_ok.mean()),
            "accuracy_under_attack": float(adv_ok.mean()),
            "robust_accuracy": float(robust_ok.mean()),
            "attack_success_rate": float((clean_ok & ~adv_ok).sum() / clean_ok.sum()) if clean_ok.sum() else None,
            "max_linf": float(torch.cat(linf_vals, dim=0).max()),
        },
    }


def evaluate_predictions(model: nn.Module, x: np.ndarray | torch.Tensor, batch_size: int = 64) -> np.ndarray:
    """Predict class indices for row tensor (N, 39) with RowTiedModel in inference_mode."""
    xt = torch.as_tensor(x, dtype=torch.float32)
    row_model = RowTiedModel(model).eval()
    preds = []
    with torch.inference_mode():
        for start in range(0, len(xt), batch_size):
            logits = _logits(row_model, xt[start : start + batch_size])
            preds.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(preds)


def evaluate_transfer(
    source_x_adv: torch.Tensor,
    source_pred_clean: np.ndarray,
    target_model: nn.Module,
    x_clean: np.ndarray | torch.Tensor,
    y: np.ndarray,
    *,
    batch_size: int = 64,
    target_pred_clean: np.ndarray | None = None,
) -> dict:
    """Pure zero-query transfer evaluation of pre-generated `source_x_adv` on `target_model`."""
    y_np = np.asarray(y, dtype=np.int64)
    if target_pred_clean is None:
        target_pred_clean = evaluate_predictions(target_model, x_clean, batch_size=batch_size)
    target_pred_adv = evaluate_predictions(target_model, source_x_adv, batch_size=batch_size)
    t_clean_ok = target_pred_clean == y_np
    t_adv_ok = target_pred_adv == y_np
    s_clean_ok = np.asarray(source_pred_clean) == y_np
    both_clean_ok = t_clean_ok & s_clean_ok
    return {
        "n": int(len(y_np)),
        "target_clean_accuracy": float(t_clean_ok.mean()),
        "target_accuracy_under_attack": float(t_adv_ok.mean()),
        "target_robust_accuracy": float((t_clean_ok & t_adv_ok).mean()),
        "transfer_asr_on_target_clean_correct": (
            float((t_clean_ok & ~t_adv_ok).sum() / t_clean_ok.sum()) if t_clean_ok.sum() else None
        ),
        "transfer_asr_on_mutual_clean_correct": (
            float((both_clean_ok & ~t_adv_ok).sum() / both_clean_ok.sum()) if both_clean_ok.sum() else None
        ),
        "mutual_clean_correct_count": int(both_clean_ok.sum()),
        "pred_adv": target_pred_adv,
    }
