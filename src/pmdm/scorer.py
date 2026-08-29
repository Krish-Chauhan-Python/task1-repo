"""Feature extraction and dependency-free candidate scoring."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Optional

import numpy as np

from .candidates import Candidate
from .config import PREP
from .official_metric import iou_matrix
from .preprocess import load_prepared

FEATURE_SCHEMA_VERSION = "2.0"
FEATURE_NAMES = [
    "width", "height", "area", "aspect_ratio", "log_area",
    "rel_cx", "rel_cy", "dist_from_border",
    "score_raw", "is_neural", "is_classical", "neural_score", "classical_score",
    "t_ink_mean", "p_ink_mean", "diff_mean", "diff_max", "diff_std",
    "signed_diff_mean", "positive_fraction",
]


def _source_flags(source: str, score: float) -> tuple[float, float, float, float]:
    neural = "neural" in source
    classical = "classical" in source
    if neural == classical:
        raise ValueError(f"Candidate source must be neural or classical, got {source!r}")
    return float(neural), float(classical), float(score if neural else 0.0), float(score if classical else 0.0)


def extract_features(candidate: Candidate, split: str, idx: int,
                     prep_root: Optional[Path] = None, image_cache: Optional[dict] = None) -> dict[str, float]:
    """Return deterministic geometry, source, and local ink features."""
    neural, classical, neural_score, classical_score = _source_flags(candidate.source, candidate.confidence)
    root = prep_root or PREP
    cache_key = (split, idx)
    if image_cache is not None and cache_key in image_cache:
        tn, pn = image_cache[cache_key]
    else:
        _, _, tn, pn = load_prepared(split, idx, root)
        if image_cache is not None:
            image_cache[cache_key] = (tn, pn)
    h, w = tn.shape[:2]
    x1, y1, x2, y2 = candidate.box
    x1, x2 = max(0, min(x1, w)), max(0, min(x2, w))
    y1, y2 = max(0, min(y1, h)), max(0, min(y2, h))
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    if y2 > y1 and x2 > x1:
        template = tn[y1:y2, x1:x2].astype(np.float32)
        photo = pn[y1:y2, x1:x2].astype(np.float32)
        signed = photo - template
        difference = np.abs(signed)
        ink = {
            "t_ink_mean": float(template.mean()), "p_ink_mean": float(photo.mean()),
            "diff_mean": float(difference.mean()), "diff_max": float(difference.max()),
            "diff_std": float(difference.std()), "signed_diff_mean": float(signed.mean()),
            "positive_fraction": float((signed > 0).mean()),
        }
    else:
        ink = {name: 0.0 for name in FEATURE_NAMES[-7:]}
    return {
        "width": float(bw), "height": float(bh), "area": float(bw * bh),
        "aspect_ratio": float(bw / bh), "log_area": float(np.log1p(bw * bh)),
        "rel_cx": float(cx / max(1, w)), "rel_cy": float(cy / max(1, h)),
        "dist_from_border": float(min(cx, cy, w - cx, h - cy) / max(1, min(w, h))),
        "score_raw": float(candidate.confidence), "is_neural": neural, "is_classical": classical,
        "neural_score": neural_score, "classical_score": classical_score, **ink,
    }


def build_feature_matrix(candidates: list[Candidate], split: str, idx: int,
                         prep_root: Optional[Path] = None) -> np.ndarray:
    cache: dict = {}
    rows = [[extract_features(c, split, idx, prep_root, cache)[name] for name in FEATURE_NAMES]
            for c in candidates]
    matrix = np.asarray(rows, dtype=np.float32) if rows else np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError(f"Non-finite scorer features for {split}_{idx:03d}")
    return matrix


def label_candidates(candidates: list[Candidate], gt_boxes: np.ndarray,
                     iou_threshold: float = 0.5) -> np.ndarray:
    """Label every individually valid proposal, allowing cross-source duplicates."""
    if not candidates or len(gt_boxes) == 0:
        return np.zeros(len(candidates), dtype=np.float32)
    boxes = np.asarray([c.box for c in candidates], dtype=np.float32)
    return (iou_matrix(boxes, gt_boxes).max(axis=1) >= iou_threshold).astype(np.float32)


class SimpleScorer:
    """Regularized logistic scorer serialized as portable JSON."""
    def __init__(self) -> None:
        self.weights: Optional[np.ndarray] = None
        self.bias = 0.0
        self.feature_names = list(FEATURE_NAMES)
        self.schema_version = FEATURE_SCHEMA_VERSION
        self._mean: Optional[np.ndarray] = None
        self._std: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray, *, lr: float = 0.05,
            epochs: int = 500, reg: float = 0.01, verbose: bool = False,
            progress_every: int = 25, progress_prefix: str = "scorer") -> "SimpleScorer":
        if X.ndim != 2 or X.shape[1] != len(FEATURE_NAMES) or len(X) != len(y):
            raise ValueError("Invalid scorer training matrix")
        if len(X) == 0 or not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("Scorer training data is empty or non-finite")
        if len(np.unique(y)) < 2:
            raise ValueError("Scorer training requires positive and negative rows")
        self._mean = X.mean(axis=0).astype(np.float32)
        self._std = np.maximum(X.std(axis=0), 1e-8).astype(np.float32)
        norm = (X - self._mean) / self._std
        weights = np.zeros(X.shape[1], dtype=np.float64)
        bias = 0.0
        for epoch in range(epochs):
            probs = 1.0 / (1.0 + np.exp(-np.clip(norm @ weights + bias, -30, 30)))
            weights -= lr * (norm.T @ (probs - y) / len(y) + reg * weights)
            bias -= lr * float((probs - y).mean())
            if verbose and (epoch == 0 or (epoch + 1) % progress_every == 0 or epoch + 1 == epochs):
                refreshed = 1.0 / (1.0 + np.exp(-np.clip(norm @ weights + bias, -30, 30)))
                predicted = refreshed >= 0.5
                tp = int(np.logical_and(predicted, y == 1).sum())
                fp = int(np.logical_and(predicted, y == 0).sum())
                fn = int(np.logical_and(~predicted, y == 1).sum())
                precision = tp / max(1, tp + fp)
                recall = tp / max(1, tp + fn)
                f1 = 2 * precision * recall / max(1e-9, precision + recall)
                loss = float(np.mean(np.logaddexp(0.0, norm @ weights + bias) - y * (norm @ weights + bias))
                             + 0.5 * reg * np.square(weights).sum())
                print(f"[{progress_prefix}] epoch {epoch + 1:03d}/{epochs} "
                      f"loss={loss:.5f} tp={tp} fp={fp} fn={fn} "
                      f"precision={precision:.4f} recall={recall:.4f} f1={f1:.4f}", flush=True)
        self.weights, self.bias = weights.astype(np.float32), float(bias)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None or self._mean is None or self._std is None:
            raise RuntimeError("Scorer not trained")
        if X.ndim != 2 or X.shape[1] != len(self.feature_names) or not np.isfinite(X).all():
            raise ValueError("Invalid scorer feature matrix")
        logits = ((X - self._mean) / self._std) @ self.weights + self.bias
        return (1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))).astype(np.float32)

    def score_candidates(self, candidates: list[Candidate], split: str, idx: int,
                         prep_root: Optional[Path] = None) -> list[Candidate]:
        probabilities = self.predict(build_feature_matrix(candidates, split, idx, prep_root))
        return [replace(c, confidence=float(p), diagnostics={**c.diagnostics, "raw_confidence": c.confidence})
                for c, p in zip(candidates, probabilities)]

    def save(self, path: Path) -> None:
        if self.weights is None or self._mean is None or self._std is None:
            raise RuntimeError("Cannot save an untrained scorer")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"schema_version": self.schema_version,
            "feature_names": self.feature_names, "weights": self.weights.tolist(), "bias": self.bias,
            "mean": self._mean.tolist(), "std": self._std.tolist()}, indent=2, sort_keys=True))

    @classmethod
    def load(cls, path: Path) -> "SimpleScorer":
        state = json.loads(path.read_text())
        if state.get("schema_version") != FEATURE_SCHEMA_VERSION or state.get("feature_names") != FEATURE_NAMES:
            raise ValueError("Scorer feature schema mismatch")
        scorer = cls()
        scorer.weights = np.asarray(state["weights"], dtype=np.float32)
        scorer.bias = float(state["bias"])
        scorer._mean = np.asarray(state["mean"], dtype=np.float32)
        scorer._std = np.asarray(state["std"], dtype=np.float32)
        if any(len(value) != len(FEATURE_NAMES) for value in (scorer.weights, scorer._mean, scorer._std)):
            raise ValueError("Scorer parameter length mismatch")
        return scorer
