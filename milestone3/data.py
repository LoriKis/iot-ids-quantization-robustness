"""Milestone 3 frozen group-disjoint data loader, train-only scaler, and test partition guard."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from .common import DATA_SHA, DEFAULT_SPLIT_DIR, ROOT, digest, sha256_file

PARTITIONS = ("train", "validation", "test")


class DataIntegrityError(RuntimeError):
    """Raised if dataset, split manifest, or scaler fails verification."""


class PartitionGuardError(RuntimeError):
    """Raised when attempting to access the test partition without a verified evaluation freeze."""


@dataclass(frozen=True)
class EvalFreeze:
    path: Path
    sha256: str
    data: dict


def id_hash(ids) -> str:
    return digest([int(i) for i in sorted(ids)])


def verify_eval_freeze(freeze_path: Path | str, confirm_freeze: str) -> EvalFreeze:
    path = Path(freeze_path)
    if not path.is_file():
        raise PartitionGuardError(f"Freeze file not found: {path}")
    actual = sha256_file(path)
    if actual != confirm_freeze:
        raise PartitionGuardError(f"--confirm-freeze {confirm_freeze} does not match {path} SHA-256 {actual}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if "test_partition_id_sha256" not in data:
        raise PartitionGuardError("Freeze file missing test_partition_id_sha256")
    return EvalFreeze(path=path, sha256=actual, data=data)


def _scaler_from_document(doc: dict) -> MinMaxScaler:
    scaler = MinMaxScaler(feature_range=tuple(doc["feature_range"]), clip=bool(doc["clip"]))
    scaler.data_min_ = np.array(doc["data_min"], dtype=np.float64)
    scaler.data_max_ = np.array(doc["data_max"], dtype=np.float64)
    scaler.data_range_ = np.array(doc["data_range"], dtype=np.float64)
    scaler.scale_ = np.array(doc["scale"], dtype=np.float64)
    scaler.min_ = np.array(doc["min"], dtype=np.float64)
    scaler.n_samples_seen_ = int(doc["n_samples_seen"])
    scaler.n_features_in_ = len(scaler.data_min_)
    return scaler


def _verify_split_document(split: dict) -> None:
    body = {k: v for k, v in split.items() if k != "manifest_sha256"}
    if digest(body) != split.get("manifest_sha256"):
        raise DataIntegrityError("split_m2.json manifest_sha256 mismatch")
    n_rows = split["dataset"]["rows"]
    seen = []
    for p in PARTITIONS:
        ids = split["row_ids"][p]
        if id_hash(ids) != split["id_sha256"][p]:
            raise DataIntegrityError(f"Partition {p} id_sha256 mismatch")
        seen.extend(ids)
    if len(seen) != n_rows or len(set(seen)) != n_rows:
        raise DataIntegrityError("Split partitions do not cover all rows exactly once")


def _verify_scaler(scaler_doc: dict, raw: np.ndarray, train_ids: np.ndarray, expected_train_hash: str) -> None:
    if scaler_doc.get("train_ids_sha256") != expected_train_hash or scaler_doc["train_ids_sha256"] != id_hash(train_ids):
        raise DataIntegrityError("Scaler train_ids_sha256 does not match frozen training IDs")
    rows = raw[train_ids]
    data_min, data_max = rows.min(0), rows.max(0)
    if not (np.array_equal(np.array(scaler_doc["data_min"]), data_min)
            and np.array_equal(np.array(scaler_doc["data_max"]), data_max)):
        raise DataIntegrityError("Scaler min/max differ from frozen training rows")


def stratified_cap(indices, y, per_class: int, seed: int) -> np.ndarray:
    """Deterministic stratified cap matching M2 data.stratified_cap (sorted selected positions)."""
    indices = np.asarray(indices)
    y_arr = np.asarray(y)
    rng = np.random.default_rng(seed)
    chosen = []
    for cls in sorted(np.unique(y_arr).tolist()):
        cls_idx = indices[y_arr == cls]
        if len(cls_idx) <= per_class:
            chosen.append(cls_idx)
        else:
            pick = rng.choice(len(cls_idx), size=per_class, replace=False)
            chosen.append(np.sort(cls_idx[pick]))
    return np.sort(np.concatenate(chosen))


def load_arrays(
    split_dir: Path | str = DEFAULT_SPLIT_DIR,
    partitions: tuple[str, ...] = ("train", "validation"),
    *,
    purpose: str | None = None,
    freeze: EvalFreeze | None = None,
    dataset_path: Path | str | None = None,
    table: tuple[np.ndarray, np.ndarray, list[str], list[str]] | None = None,
) -> dict:
    """Load verified, train-only MinMax-scaled arrays for requested partitions.

    Test partition requires `purpose="final_test"` and a verified `EvalFreeze` (or `purpose="audit"` without models).
    """
    split_dir = Path(split_dir)
    partitions = tuple(partitions)
    if any(p not in PARTITIONS for p in partitions):
        raise PartitionGuardError(f"Unknown partition in {partitions}")
    if "test" in partitions:
        if purpose != "final_test":
            raise PartitionGuardError(
                "Test partition access refused: requires purpose='final_test' with a verified EvalFreeze"
            )
        if not isinstance(freeze, EvalFreeze):
            raise PartitionGuardError("purpose='final_test' requires a verified EvalFreeze object")
        if sha256_file(freeze.path) != freeze.sha256:
            raise PartitionGuardError("Freeze file changed after verification")

    split = json.loads((split_dir / "split_m2.json").read_text(encoding="utf-8"))
    scaler_doc = json.loads((split_dir / "scaler_minmax.json").read_text(encoding="utf-8"))
    _verify_split_document(split)

    if "test" in partitions and freeze is not None:
        if freeze.data["test_partition_id_sha256"] != split["id_sha256"]["test"]:
            raise PartitionGuardError("Freeze test_partition_id_sha256 does not match split_m2.json")

    ds = split["dataset"]
    if table is not None:
        raw, y, feature_names, class_names = table
    else:
        csv_path = Path(dataset_path) if dataset_path is not None else (ROOT / ds["path"])
        if sha256_file(csv_path) != ds["sha256"] or ds["sha256"] != DATA_SHA:
            raise DataIntegrityError(f"Dataset SHA-256 mismatch at {csv_path}")
        df = pd.read_csv(csv_path)
        feature_names = list(ds["feature_names"])
        class_names = list(ds["class_names"])
        if list(df.columns) != feature_names + ["Label"]:
            raise DataIntegrityError("CSV columns do not match split_m2.json schema")
        raw = df[feature_names].to_numpy(dtype=np.float64)
        label_map = {name: i for i, name in enumerate(class_names)}
        y = df["Label"].map(label_map).to_numpy(dtype=np.int64)
        if not np.isfinite(raw).all():
            raise DataIntegrityError("Dataset contains non-finite values")
        train_ids = np.array(split["row_ids"]["train"], dtype=np.int64)
        _verify_scaler(scaler_doc, raw, train_ids, split["id_sha256"]["train"])

    scaler = _scaler_from_document(scaler_doc)
    out = {
        "_meta": {
            "split_seed": split["split_seed"],
            "manifest_sha256": split["manifest_sha256"],
            "feature_names": feature_names,
            "class_names": class_names,
            "id_sha256": split["id_sha256"],
            "partition_rows": split["partition_rows"],
        }
    }
    for p in partitions:
        ids = np.array(split["row_ids"][p], dtype=np.int64)
        x = scaler.transform(raw[ids]).astype(np.float32)
        out[p] = {"ids": ids, "x": x, "y": y[ids].copy()}
    return out
