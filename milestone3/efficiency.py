"""Milestone 3 efficiency benchmarking harness: fresh-process interleaved latency, size, and peak memory."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from .common import ROOT, atomic_json, derived_seed, make_model, state_bytes
from .quantization import load_int8

SEQUENCE_LENGTH = 50


def peak_memory_bytes() -> tuple[int | None, str]:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024, "VmHWM"
    except OSError:
        pass
    import resource
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # macOS ru_maxrss is bytes; Linux ru_maxrss is KiB (already handled by VmHWM above)
    if sys.platform == "darwin":
        return rss, "ru_maxrss_bytes"
    return rss * 1024, "ru_maxrss"


def _summarize_samples(samples_ns: list[int], batch_size: int) -> dict:
    ms = np.asarray(samples_ns, dtype=np.float64) / 1e6
    median = float(np.median(ms))
    return {
        "batch_size": batch_size,
        "n": int(ms.size),
        "median_ms": median,
        "p95_ms": float(np.percentile(ms, 95)),
        "min_ms": float(ms.min()),
        "per_example_median_ms": median / batch_size,
        "throughput_samples_per_s": batch_size / (median / 1e3),
    }


def _measure(fn, warmup: int, timed: int) -> list[int]:
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(timed):
        t0 = time.perf_counter_ns()
        fn()
        out.append(time.perf_counter_ns() - t0)
    return out


def child_measure(spec: dict) -> dict:
    torch.set_num_threads(int(spec["threads"]))
    rows_np = np.load(spec["rows_path"])
    rows = torch.from_numpy(np.ascontiguousarray(rows_np, dtype=np.float32))
    arch = spec["architecture"]
    if spec["kind"] == "fp32":
        payload = torch.load(spec["checkpoint"], map_location="cpu", weights_only=True)
        model = make_model(arch).cpu().eval()
        model.load_state_dict(payload["state_dict"], strict=True)
    else:
        calib_x = torch.load(spec["calibration_path"], map_location="cpu", weights_only=True)
        parent_payload = torch.load(spec["float_checkpoint"], map_location="cpu", weights_only=True)
        parent = make_model(arch).cpu().eval()
        parent.load_state_dict(parent_payload["state_dict"], strict=True)
        model = load_int8(spec["state"], parent, calib_x)

    baseline_rss = psutil.Process().memory_info().rss
    n_rows = len(rows)
    b256_size = min(int(spec["batch_size"]), n_rows)

    def forward(batch_rows):
        return model(batch_rows.unsqueeze(1).repeat(1, SEQUENCE_LENGTH, 1))["logits"].argmax(1)

    idx = {"i": 0}

    def single():
        i = idx["i"] % n_rows
        idx["i"] += 1
        return forward(rows[i : i + 1])

    with torch.inference_mode():
        b1 = _summarize_samples(_measure(single, spec["batch1_warmup"], spec["batch1_timed"]), 1)
        b256 = _summarize_samples(_measure(lambda: forward(rows[:b256_size]), spec["batch256_warmup"], spec["batch256_timed"]), b256_size)
        preds = forward(rows[:b256_size]).numpy().astype("<i8")

    peak_bytes, metric_name = peak_memory_bytes()
    return {
        "variant": spec["variant"],
        "kind": spec["kind"],
        "scope": spec.get("scope", "none"),
        "torch_threads": torch.get_num_threads(),
        "quantized_engine": torch.backends.quantized.engine,
        "state_dict_bytes": state_bytes(model),
        "baseline_rss_bytes": int(baseline_rss),
        "peak_memory_bytes": peak_bytes,
        "peak_memory_metric": metric_name,
        "peak_above_baseline_bytes": None if peak_bytes is None else int(peak_bytes - baseline_rss),
        "batch1": b1,
        "batch256": b256,
        "predictions_sha256": hashlib.sha256(preds.tobytes()).hexdigest(),
    }


def run_efficiency_suite(
    model_specs: dict[str, dict],
    val_x: np.ndarray,
    val_ids: np.ndarray,
    out_dir: Path,
    *,
    split_seed: int = 20270,
    repetitions: int = 3,
    threads: int = 1,
    count: int = 256,
    batch1_warmup: int = 20,
    batch1_timed: int = 200,
    batch256_warmup: int = 5,
    batch256_timed: int = 30,
) -> dict:
    out_dir = Path(out_dir)
    summary_path = out_dir / "efficiency.json"
    if summary_path.is_file():
        return json.loads(summary_path.read_text(encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    n_pick = min(count, len(val_x))
    rng = np.random.default_rng(derived_seed("efficiency-rows", split_seed))
    pick = np.sort(rng.choice(len(val_x), size=n_pick, replace=False))
    rows_np = np.ascontiguousarray(val_x[pick], dtype=np.float32)
    rows_path = out_dir / "fixed_rows.npy"
    np.save(rows_path, rows_np)

    measurements = []
    variants = list(model_specs.keys())
    idx = 0
    for rep in range(1, repetitions + 1):
        for var in variants:
            idx += 1
            spec_path = out_dir / "specs" / f"{idx:03d}_{var}.json"
            res_path = out_dir / "results" / f"{idx:03d}_{var}.json"
            spec = {
                **model_specs[var],
                "variant": var,
                "threads": threads,
                "rows_path": str(rows_path),
                "batch_size": n_pick,
                "batch1_warmup": batch1_warmup,
                "batch1_timed": batch1_timed,
                "batch256_warmup": batch256_warmup,
                "batch256_timed": batch256_timed,
            }
            atomic_json(spec_path, spec)
            env = {
                **os.environ,
                "OMP_NUM_THREADS": str(threads),
                "MKL_NUM_THREADS": str(threads),
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            done = subprocess.run(
                [sys.executable, "-B", "-m", "milestone3.efficiency", "--child", "--spec", str(spec_path), "--out", str(res_path)],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=300, check=False,
            )
            if done.returncode != 0:
                raise RuntimeError(f"Efficiency child failed for {var}: {done.stderr.strip()[-400:]}")
            res = json.loads(res_path.read_text(encoding="utf-8"))
            measurements.append({"index": idx, "repetition": rep, "variant": var, "result": res})

    summary = {}
    for var in variants:
        runs = [m["result"] for m in measurements if m["variant"] == var]
        summary[var] = {
            "n_runs": len(runs),
            "kind": runs[0]["kind"],
            "scope": runs[0]["scope"],
            "state_dict_bytes": int(np.median([r["state_dict_bytes"] for r in runs])),
            "batch1_median_ms": float(np.median([r["batch1"]["median_ms"] for r in runs])),
            "batch1_p95_ms": float(np.median([r["batch1"]["p95_ms"] for r in runs])),
            "batch256_per_example_ms": float(np.median([r["batch256"]["per_example_median_ms"] for r in runs])),
            "batch256_throughput_samples_per_s": float(np.median([r["batch256"]["throughput_samples_per_s"] for r in runs])),
            "peak_memory_mb": float(np.median([r["peak_memory_bytes"] for r in runs if r["peak_memory_bytes"] is not None])) / (1024 * 1024),
            "peak_above_baseline_mb": float(np.median([r["peak_above_baseline_bytes"] for r in runs if r["peak_above_baseline_bytes"] is not None])) / (1024 * 1024),
            "peak_memory_metric": runs[0]["peak_memory_metric"],
        }

    out = {"threads": threads, "repetitions": repetitions, "n_rows": n_pick, "summary": summary, "measurements": measurements}
    atomic_json(summary_path, out)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.child:
        parser.error("Use --child --spec ... --out ...")
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    atomic_json(args.out, child_measure(spec))
    return 0


if __name__ == "__main__":
    sys.exit(main())
