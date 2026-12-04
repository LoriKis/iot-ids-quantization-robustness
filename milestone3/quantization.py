"""Milestone 3 INT8 quantization: layer-wise PTQ ablations, QAT conversion, strict verification, and reload checks."""
from __future__ import annotations

import copy
import json
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.ao import quantization as aq
from torch.ao.nn.quantized import DeQuantize, Quantize
from torch.ao.nn.quantized import Linear as QuantizedLinear
from torch.profiler import ProfilerActivity, profile

from .common import atomic_json, atomic_torch, derived_seed, make_model, model_state_hash
from .data import id_hash, stratified_cap

SCOPES = ("classifier", "ffn", "attention", "all_linear")
EXPECTED_ISLANDS = {"classifier": 2, "ffn": 6, "attention": 12, "all_linear": 23}


class LinearIsland(nn.Module):
    """Explicit QuantStub -> Linear -> DeQuantStub island with narrow deterministic-guard exemption."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.quant = aq.QuantStub()
        self.linear = linear
        self.dequant = aq.DeQuantStub()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enabled = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        exempt = isinstance(self.linear, QuantizedLinear) and enabled
        if exempt:
            torch.use_deterministic_algorithms(False)
        try:
            return self.dequant(self.linear(self.quant(x)))
        finally:
            if exempt:
                torch.use_deterministic_algorithms(True, warn_only=warn_only)


def selected_names(model: nn.Module, scope: str) -> list[str]:
    if scope not in SCOPES:
        raise ValueError(f"Unknown quantization scope {scope!r}; expected one of {SCOPES}")
    return [
        name
        for name, module in model.named_modules()
        if type(module) is nn.Linear
        and (
            scope == "all_linear"
            or (scope == "classifier" and name.startswith("classification_head."))
            or (scope == "ffn" and ".ff." in name)
            or (scope == "attention" and ".attn.W_" in name)
        )
    ]


def _replace_submodule(model: nn.Module, name: str, module: nn.Module) -> None:
    parent, _, leaf = name.rpartition(".")
    setattr(model.get_submodule(parent) if parent else model, leaf, module)


def calibration_subset(train_x: np.ndarray, train_y: np.ndarray, train_ids: np.ndarray,
                       *, per_class: int = 20, split_seed: int = 20270, seq_len: int = 50) -> dict:
    """Stratified calibration rows from the training partition only."""
    seed = derived_seed("calibration", split_seed)
    local = stratified_cap(np.arange(len(train_y)), train_y, per_class, seed)
    selected_ids = np.asarray(train_ids)[local]
    x_rows = np.asarray(train_x, dtype=np.float32)[local]
    x_seq = torch.from_numpy(np.ascontiguousarray(np.repeat(x_rows[:, None, :], seq_len, axis=1)))
    return {
        "partition": "train",
        "per_class": per_class,
        "seed": seed,
        "n": int(len(local)),
        "ids": [int(i) for i in selected_ids],
        "id_sha256": id_hash(selected_ids),
        "per_class_counts": np.bincount(train_y[local], minlength=int(train_y.max()) + 1).tolist(),
        "x": x_seq,
    }


def prepare_static(model: nn.Module, scope: str, example: torch.Tensor, *, qat: bool = False,
                   backend: str = "fbgemm") -> tuple[nn.Module, list[str]]:
    if backend not in torch.backends.quantized.supported_engines:
        raise RuntimeError(f"Unsupported quantization backend {backend!r} (supported: {torch.backends.quantized.supported_engines})")
    torch.backends.quantized.engine = backend
    converted = copy.deepcopy(model).cpu().eval()
    names = selected_names(converted, scope)
    if not names:
        raise RuntimeError(f"Scope {scope!r} selected 0 Linear modules")
    for name in names:
        _replace_submodule(converted, name, LinearIsland(converted.get_submodule(name)))
    with torch.inference_mode():
        expected = model.cpu().eval()(example)["logits"]
        observed = converted(example)["logits"]
        torch.testing.assert_close(expected, observed, rtol=0, atol=0)
    converted.qconfig = None
    qcfg = aq.get_default_qat_qconfig(backend) if qat else aq.get_default_qconfig(backend)
    for name in names:
        converted.get_submodule(name).qconfig = qcfg
    if qat:
        converted.train()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            aq.prepare_qat(converted, inplace=True)
    else:
        aq.prepare(converted, inplace=True)
    return converted, names


def profile_quantized_ops(model: nn.Module, example: torch.Tensor) -> dict:
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        with torch.inference_mode():
            model(example)
    rows = [(e.key, e.count) for e in prof.key_averages() if "quantiz" in e.key]
    return {
        "operators": {k: c for k, c in sorted(rows)},
        "quantized_linear_calls": sum(c for k, c in rows if k == "quantized::linear"),
    }


def verify_converted(q: nn.Module, requested: list[str], *, scope: str, backend: str,
                     float_model: nn.Module | None = None, example: torch.Tensor | None = None) -> dict:
    """Strictly validate that requested islands are real INT8 QuantizedLinear and no observers/fakequant remain."""
    expected_count = EXPECTED_ISLANDS[scope]
    if len(requested) != expected_count:
        raise RuntimeError(f"Scope {scope}: expected {expected_count} islands, got {len(requested)}")
    requested_set = set(requested)
    problems = []
    packed = []
    allowed_qschemes = (
        (torch.per_channel_affine,) if backend == "fbgemm"
        else (torch.per_channel_affine, torch.per_tensor_affine, torch.per_tensor_symmetric)
    )
    for name in requested:
        island = q.get_submodule(name)
        if not isinstance(island, LinearIsland):
            problems.append(f"{name}: not a LinearIsland ({type(island).__name__})")
            continue
        lin = island.linear
        if type(lin) is not QuantizedLinear:
            problems.append(f"{name}: linear is {type(lin).__name__}, not QuantizedLinear")
            continue
        if type(island.quant) is not Quantize or type(island.dequant) is not DeQuantize:
            problems.append(f"{name}: Quantize/DeQuantize stubs not converted")
        weight = lin.weight()
        if not weight.is_quantized or weight.dtype != torch.qint8 or weight.qscheme() not in allowed_qschemes:
            problems.append(f"{name}: unexpected weight {weight.dtype}/{weight.qscheme()}")
        packed.append({
            "name": name,
            "weight_dtype": str(weight.dtype),
            "weight_qscheme": str(weight.qscheme()),
            "weight_shape": list(weight.shape),
            "input_scale": float(island.quant.scale),
            "output_scale": float(lin.scale),
            "output_zero_point": int(lin.zero_point),
        })

    for name, module in q.named_modules():
        if isinstance(module, (aq.FakeQuantizeBase, aq.ObserverBase)):
            problems.append(f"{name or '<root>'}: {type(module).__name__} left after convert")
        elif isinstance(module, (aq.QuantStub, aq.DeQuantStub)):
            problems.append(f"{name}: unconverted {type(module).__name__}")
        elif isinstance(module, nn.Linear) and name in requested_set:
            problems.append(f"{name}: requested module remained float nn.Linear")

    if float_model is not None and sorted(requested) != sorted(selected_names(float_model, scope)):
        problems.append("requested islands differ from float_model selected_names")

    profiled = None
    if example is not None and not problems:
        profiled = profile_quantized_ops(q, example)
        if profiled["quantized_linear_calls"] < len(requested):
            problems.append(
                f"profiler recorded {profiled['quantized_linear_calls']} quantized::linear calls, expected >= {len(requested)}"
            )

    if problems:
        raise RuntimeError("Converted INT8 verification failed: " + "; ".join(problems))

    return {
        "scope": scope,
        "backend": backend,
        "n_islands": len(requested),
        "packed_weights": packed,
        "quantize_modules": sum(isinstance(m, Quantize) for m in q.modules()),
        "dequantize_modules": sum(isinstance(m, DeQuantize) for m in q.modules()),
        "profiler": profiled,
    }


def parameter_counts(float_model: nn.Module, requested: list[str]) -> dict:
    total = sum(p.numel() for p in float_model.parameters())
    int8_weights = 0
    bias_elems = 0
    for name in requested:
        lin = float_model.get_submodule(name)
        int8_weights += lin.weight.numel()
        bias_elems += lin.bias.numel() if lin.bias is not None else 0
    return {
        "total_parameters": int(total),
        "int8_weight_elements": int(int8_weights),
        "fp32_bias_elements_in_quantized_linear": int(bias_elems),
        "fp32_parameters_not_quantized": int(total - int8_weights),
        "int8_weight_share": float(int8_weights / total),
    }


def ptq_convert(float_model: nn.Module, calibration: dict, *, scope: str, backend: str = "fbgemm",
                batch_size: int = 32, eval_x: torch.Tensor | None = None) -> tuple[nn.Module, dict]:
    """Run static PTQ for `scope` and verify all converted islands."""
    float_model = float_model.cpu().eval()
    calib_x = calibration["x"]
    q, names = prepare_static(float_model, scope, calib_x[:2], qat=False, backend=backend)
    with torch.inference_mode():
        for batch in calib_x.split(batch_size):
            q(batch)
    q.eval()
    aq.convert(q, inplace=True)
    probe = calib_x[:4] if eval_x is None else eval_x[:4]
    structure = verify_converted(q, names, scope=scope, backend=backend, float_model=float_model, example=probe)
    counts = parameter_counts(float_model, names)
    meta = {
        "scope": scope,
        "mode": "static",
        "backend": backend,
        "requested": names,
        "parameter_counts": counts,
        "structure": structure,
        "float_state_hash": model_state_hash(float_model),
        "int8_state_hash": model_state_hash(q),
        "calibration_n": calibration["n"],
        "calibration_id_sha256": calibration["id_sha256"],
    }
    return q, meta


def save_quantized(out_dir: Path | str, q: nn.Module, meta: dict, architecture: dict,
                   calibration_x: torch.Tensor, float_model: nn.Module) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "state.pt"
    payload = {
        "state_dict": q.state_dict(),
        "architecture": architecture,
        "scope": meta["scope"],
        "backend": meta["backend"],
        "mode": meta["mode"],
        "float_state_hash": meta["float_state_hash"],
        "int8_state_hash": meta["int8_state_hash"],
        "calibration_id_sha256": meta["calibration_id_sha256"],
    }
    atomic_torch(state_path, payload)
    reloaded = load_int8(state_path, float_model, calibration_x)
    with torch.inference_mode():
        a = q(calibration_x[:16])["logits"]
        b = reloaded(calibration_x[:16])["logits"]
        if not torch.equal(a, b):
            raise RuntimeError("Reloaded INT8 model logits do not match saved model bitwise")
    meta_out = {**meta, "reload_bitwise_equal": True, "reloaded_state_hash": model_state_hash(reloaded)}
    atomic_json(out_dir / "conversion.json", meta_out)
    return meta_out


def load_int8(state_path: Path | str, float_model: nn.Module | None, calibration_x: torch.Tensor) -> nn.Module:
    payload = torch.load(state_path, map_location="cpu", weights_only=True)
    backend = payload["backend"]
    scope = payload["scope"]
    base = float_model.cpu().eval() if float_model is not None else make_model(payload["architecture"]).cpu().eval()
    q, _ = prepare_static(base, scope, calibration_x[:2], qat=False, backend=backend)
    with torch.inference_mode():
        q(calibration_x[:2])
    q.eval()
    aq.convert(q, inplace=True)
    q.load_state_dict(payload["state_dict"], strict=True)
    return q.eval()


class _BPDA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, target: nn.Module, weight: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(weight)
        return target(x.detach())

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        weight, = ctx.saved_tensors
        return grad.matmul(weight), None, None


class BPDALinear(nn.Module):
    """Exact-forward INT8 module with dequantized-weight linear backward approximation."""

    def __init__(self, target: nn.Module):
        super().__init__()
        self.target = target
        linear = target.linear if isinstance(target, LinearIsland) else target
        self.register_buffer("weight", linear.weight().dequantize())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _BPDA.apply(x, self.target, self.weight)


def bpda_model(target: nn.Module, requested: list[str], example: torch.Tensor) -> nn.Module:
    """Wrap `requested` INT8 islands with BPDALinear and verify exact forward logit equivalence."""
    model = copy.deepcopy(target).cpu().eval()
    for name in requested:
        _replace_submodule(model, name, BPDALinear(model.get_submodule(name)))
    with torch.no_grad():
        a = target.cpu().eval()(example)["logits"]
        b = model(example)["logits"]
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    return model
