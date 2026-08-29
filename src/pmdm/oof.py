"""Leakage-safe out-of-fold candidate artifacts."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import N_FOLDS, N_TRAIN
from .folds import split as fold_split


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pair_key(idx: int) -> str:
    return f"train_{idx:03d}"


def indices_in_npz(path: Path) -> set[int]:
    with np.load(path) as data:
        keys = {name.rsplit("__", 1)[0] for name in data.files}
        result: set[int] = set()
        for key in keys:
            if f"{key}__boxes" not in data or f"{key}__scores" not in data:
                raise ValueError(f"Incomplete candidate entry {key} in {path}")
            try:
                result.add(int(key.split("_")[-1]))
            except ValueError as exc:
                raise ValueError(f"Invalid OOF key {key} in {path}") from exc
        return result


@dataclass(frozen=True)
class OOFArtifact:
    fold: int
    path: Path
    manifest_path: Path
    indices: tuple[int, ...]


def write_manifest(path: Path, fold: int, checkpoint: Path, *, score_thr: float,
                   backbone: str, metrics: dict) -> Path:
    manifest = {
        "version": 1,
        "fold": fold,
        "indices": fold_split(fold)[1],
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "backbone": backbone,
        "score_thr": score_thr,
        "postprocess": {"snap": True, "polarity": True},
        "metrics": metrics,
    }
    manifest_path = path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest_path


def validate_fold_artifact(path: Path, fold: int) -> OOFArtifact:
    if not path.exists():
        raise FileNotFoundError(path)
    expected = set(fold_split(fold)[1])
    actual = indices_in_npz(path)
    if actual != expected:
        raise ValueError(
            f"Fold {fold} OOF indices differ from its held-out split: "
            f"missing={sorted(expected - actual)} extra={sorted(actual - expected)}"
        )
    manifest_path = path.with_suffix(".manifest.json")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("fold") != fold or set(manifest.get("indices", [])) != expected:
            raise ValueError(f"Invalid OOF manifest: {manifest_path}")
    return OOFArtifact(fold, path, manifest_path, tuple(sorted(actual)))


def discover_complete_oof(root: Path, backbone: str = "convnext_tiny") -> list[OOFArtifact]:
    artifacts = [
        validate_fold_artifact(root / f"fold{fold}_{backbone}.npz", fold)
        for fold in range(N_FOLDS)
    ]
    coverage = [idx for artifact in artifacts for idx in artifact.indices]
    if len(coverage) != N_TRAIN or set(coverage) != set(range(N_TRAIN)):
        raise ValueError("OOF artifacts do not cover each of the 200 training pairs exactly once")
    return artifacts
