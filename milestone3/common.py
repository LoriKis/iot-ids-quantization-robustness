"""Shared paths, hashing, atomic I/O, seeding, and model construction for Milestone 3."""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream" / "PAVE_artifact"
PIN = "e73911bbdb241f3fb6c5de346139010c4aadefd4"
DATA_SHA = "0d869e334cc9a2795c96996fbde8fb04a8acac61f5e67c5d46aee2b0717a53ed"
MODEL_FILE_SHA = "da536d291e07828430ce67acd14cde56bc3f4292aa8820601700923dbb315d05"
DEFAULT_SPLIT_DIR = ROOT / "reports" / "milestone2" / "evidence" / "v4-base" / "reports" / "milestone2b" / "split_v2"

_MODEL_CLASS = None


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path | str, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(value, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_torch(path: Path | str, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    os.close(fd)
    try:
        torch.save(value, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def derived_seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).digest()[:8], "big") & (2**63 - 1)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(int(seed) & 0xFFFFFFFF)
    torch.manual_seed(seed)


def epoch_batches(n_rows: int, batch_size: int, perm) -> list:
    return [perm[i : i + batch_size] for i in range(0, n_rows, batch_size)]


def load_pave_model_class():
    global _MODEL_CLASS
    if _MODEL_CLASS is not None:
        return _MODEL_CLASS
    model_path = UPSTREAM / "code" / "models" / "standard_transformer.py"
    if not model_path.is_file():
        raise FileNotFoundError(f"Upstream PAVE model file missing: {model_path}")
    actual_sha = hashlib.sha256(model_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if actual_sha != MODEL_FILE_SHA:
        raise RuntimeError(f"PAVE model SHA-256 mismatch: expected {MODEL_FILE_SHA}, got {actual_sha}")
    spec = importlib.util.spec_from_file_location("pave_standard_transformer", model_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    _MODEL_CLASS = mod.StandardTransformerIDS
    return _MODEL_CLASS


def make_model(architecture: dict) -> torch.nn.Module:
    cls = load_pave_model_class()
    return cls(**architecture)


def build_optimizer(model: torch.nn.Module, *, lr: float, weight_decay: float,
                    betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8) -> torch.optim.Optimizer:
    kw = {"lr": lr, "weight_decay": weight_decay, "betas": tuple(betas), "eps": eps, "amsgrad": False}
    if "decoupled_weight_decay" in inspect.signature(torch.optim.Adam.__init__).parameters:
        kw["decoupled_weight_decay"] = False
    opt = torch.optim.Adam(model.parameters(), **kw)
    assert type(opt) is torch.optim.Adam and not isinstance(opt, torch.optim.AdamW)
    return opt


def _owned_numpy_bytes(t: torch.Tensor) -> bytes:
    return t.detach().cpu().clone(memory_format=torch.contiguous_format).numpy().tobytes()


def model_state_hash(model: torch.nn.Module) -> str:
    """SHA-256 over state_dict handling both FP32 tensors and packed INT8 quantized tensors."""
    h = hashlib.sha256()

    def feed(key: str, val) -> None:
        if isinstance(val, torch.Tensor):
            t = val.detach().cpu()
            if t.is_quantized:
                h.update(f"{key}|quantized|{t.qscheme()}".encode("utf-8"))
                h.update(_owned_numpy_bytes(t.int_repr()))
                if t.qscheme() in (torch.per_channel_affine, torch.per_channel_symmetric):
                    h.update(_owned_numpy_bytes(t.q_per_channel_scales()))
                    h.update(_owned_numpy_bytes(t.q_per_channel_zero_points()))
                    h.update(str(t.q_per_channel_axis()).encode("utf-8"))
                else:
                    h.update(repr((t.q_scale(), t.q_zero_point())).encode("utf-8"))
            else:
                h.update(key.encode("utf-8"))
                h.update(_owned_numpy_bytes(t))
        elif isinstance(val, (tuple, list)):
            for i, item in enumerate(val):
                feed(f"{key}[{i}]", item)
        else:
            h.update(f"{key}|{val!r}".encode("utf-8"))

    for key, val in model.state_dict().items():
        feed(key, val)
    return h.hexdigest()


def state_bytes(model: torch.nn.Module) -> int:
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(model.state_dict(), tmp.name)
        return os.path.getsize(tmp.name)


def resolve_backend(requested: str, *, allow_local_fallback: bool = False) -> str:
    supported = list(torch.backends.quantized.supported_engines)
    if requested in supported:
        return requested
    if allow_local_fallback and "qnnpack" in supported:
        return "qnnpack"
    raise RuntimeError(
        f"Requested quantization backend {requested!r} is not supported on this machine "
        f"(supported: {supported}). Run on Linux x86_64 for fbgemm, or pass --allow-local-engine for local tests."
    )


def verify_dataset_and_pave(dataset_path: Path | str | None = None) -> dict:
    load_pave_model_class()
    csv_path = Path(dataset_path) if dataset_path is not None else (UPSTREAM / "data" / "balanced_CICIoT.csv")
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset CSV missing: {csv_path}")
    actual_sha = sha256_file(csv_path)
    if actual_sha != DATA_SHA:
        raise RuntimeError(f"Dataset SHA-256 mismatch: expected {DATA_SHA}, got {actual_sha}")
    return {"dataset_path": str(csv_path), "dataset_sha256": actual_sha, "pave_model_sha256": MODEL_FILE_SHA}
