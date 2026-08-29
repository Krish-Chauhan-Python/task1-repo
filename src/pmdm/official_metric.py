"""Official global F1 evaluator — Integration Plan Phase 1.

Matches the competition definition precisely:
  - TP/FP/FN are accumulated across **all** images before precision, recall
    and F1 are computed (global F1, not macro-averaged).
  - A prediction is a TP if its IoU with an unmatched ground-truth box is >= 0.5.
  - Matching is **one-to-one**, greedy, score-ordered (highest score matched first).
  - Duplicate boxes, invalid coordinates, and non-integer coordinates are rejected.

This module is the authority for final reports and submissions. The existing
``metric.py`` remains available as an internal training utility.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

IOU_THR = 0.5


# ---------------------------------------------------------------------------
# Core IoU and matching
# ---------------------------------------------------------------------------

def iou_matrix(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between pred (N,4) and gt (M,4), both x1y1x2y2."""
    if len(pred) == 0 or len(gt) == 0:
        return np.zeros((len(pred), len(gt)), dtype=np.float64)
    x1 = np.maximum(pred[:, None, 0], gt[None, :, 0])
    y1 = np.maximum(pred[:, None, 1], gt[None, :, 1])
    x2 = np.minimum(pred[:, None, 2], gt[None, :, 2])
    y2 = np.minimum(pred[:, None, 3], gt[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_p = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])
    area_g = (gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])
    union = area_p[:, None] + area_g[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def match_image_strict(
    pred: np.ndarray,
    gt: np.ndarray,
    scores: Optional[np.ndarray] = None,
    iou_thr: float = IOU_THR,
) -> dict:
    """One-to-one greedy matching for a single image.

    Returns a dict with keys: tp, fp, fn, matched_pred_idx, matched_gt_idx,
    matched_ious.
    """
    result: dict = {
        "tp": 0, "fp": 0, "fn": 0,
        "matched_pred_idx": [], "matched_gt_idx": [], "matched_ious": [],
        "n_pred": len(pred), "n_gt": len(gt),
    }
    if len(gt) == 0:
        result["fp"] = len(pred)
        return result
    if len(pred) == 0:
        result["fn"] = len(gt)
        return result

    # Sort predictions by descending score
    if scores is not None and len(scores) == len(pred):
        order = np.argsort(-scores)
        pred = pred[order]
        scores = scores[order]
    else:
        order = np.arange(len(pred))

    ious = iou_matrix(pred, gt)
    gt_used = np.zeros(len(gt), dtype=bool)

    for i in range(len(pred)):
        best_iou = 0.0
        best_j = -1
        for j in range(len(gt)):
            if gt_used[j]:
                continue
            if ious[i, j] > best_iou:
                best_iou = ious[i, j]
                best_j = j
        if best_iou >= iou_thr and best_j >= 0:
            gt_used[best_j] = True
            result["tp"] += 1
            result["matched_pred_idx"].append(int(order[i]))
            result["matched_gt_idx"].append(int(best_j))
            result["matched_ious"].append(float(best_iou))
        else:
            result["fp"] += 1

    result["fn"] = int((~gt_used).sum())
    return result


# ---------------------------------------------------------------------------
# Per-image evaluation result
# ---------------------------------------------------------------------------

@dataclass
class ImageResult:
    """Evaluation result for a single image pair."""
    pair_key: str
    tp: int = 0
    fp: int = 0
    fn: int = 0
    n_pred: int = 0
    n_gt: int = 0
    matched_ious: list[float] = field(default_factory=list)

    @property
    def precision(self) -> float:
        return self.tp / max(1, self.tp + self.fp)

    @property
    def recall(self) -> float:
        return self.tp / max(1, self.tp + self.fn)

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / max(1e-9, p + r)

    @property
    def mean_iou(self) -> float:
        return float(np.mean(self.matched_ious)) if self.matched_ious else 0.0


# ---------------------------------------------------------------------------
# Global evaluator
# ---------------------------------------------------------------------------

@dataclass
class GlobalResult:
    """Aggregated evaluation result across all images."""
    tp: int = 0
    fp: int = 0
    fn: int = 0
    image_results: list[ImageResult] = field(default_factory=list)

    @property
    def precision(self) -> float:
        return self.tp / max(1, self.tp + self.fp)

    @property
    def recall(self) -> float:
        return self.tp / max(1, self.tp + self.fn)

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / max(1e-9, p + r)

    def summary_dict(self) -> dict:
        return {
            "tp": self.tp, "fp": self.fp, "fn": self.fn,
            "precision": self.precision, "recall": self.recall, "f1": self.f1,
            "n_images": len(self.image_results),
        }


def evaluate_global(
    pred_by_key: dict[str, tuple[np.ndarray, np.ndarray]],
    gt_by_key: dict[str, np.ndarray],
    score_threshold: Optional[float] = None,
) -> GlobalResult:
    """Official global F1 evaluation.

    Parameters
    ----------
    pred_by_key : dict mapping pair_key -> (boxes (N,4), scores (N,))
    gt_by_key : dict mapping pair_key -> boxes (M,4)
    score_threshold : if not None, predictions below this are dropped

    Returns
    -------
    GlobalResult with per-image breakdowns
    """
    result = GlobalResult()
    all_keys = sorted(set(gt_by_key) | set(pred_by_key))

    for key in all_keys:
        gt_boxes = gt_by_key.get(key, np.zeros((0, 4), dtype=np.float32))
        if key in pred_by_key:
            boxes, scores = pred_by_key[key]
            if score_threshold is not None and len(boxes) > 0:
                keep = scores >= score_threshold
                boxes, scores = boxes[keep], scores[keep]
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)
            scores = np.zeros(0, dtype=np.float32)

        m = match_image_strict(boxes, gt_boxes, scores)
        img_res = ImageResult(
            pair_key=key,
            tp=m["tp"], fp=m["fp"], fn=m["fn"],
            n_pred=len(boxes), n_gt=len(gt_boxes),
            matched_ious=m["matched_ious"],
        )
        result.tp += m["tp"]
        result.fp += m["fp"]
        result.fn += m["fn"]
        result.image_results.append(img_res)

    return result


# ---------------------------------------------------------------------------
# Helpers: load predictions from npz, load GT from CSV
# ---------------------------------------------------------------------------

def load_oof_candidates(npz_path: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load out-of-fold candidates from the npz file produced by predict_oof."""
    z = np.load(npz_path)
    keys = sorted({k.split("__")[0] for k in z.files})
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for key in keys:
        boxes = z[f"{key}__boxes"]
        scores = z[f"{key}__scores"]
        out[key] = (boxes.astype(np.float32), scores.astype(np.float32))
    return out


def load_gt_by_template_key(csv_path: str) -> dict[str, np.ndarray]:
    """Load ground truth from train.csv, keyed by template_image filename."""
    df = pd.read_csv(csv_path)
    out: dict[str, list] = defaultdict(list)
    for r in df.itertuples(index=False):
        out[r.template_image].append(
            [int(r.left_x), int(r.top_y), int(r.right_x), int(r.bottom_y)]
        )
    return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}


def load_gt_by_index(csv_path: str) -> dict[int, np.ndarray]:
    """Load ground truth from train.csv, keyed by pair index."""
    df = pd.read_csv(csv_path)
    out: dict[int, list] = defaultdict(list)
    for r in df.itertuples(index=False):
        idx = int(str(r.template_image).split("_")[-1].split(".")[0])
        out[idx].append([int(r.left_x), int(r.top_y), int(r.right_x), int(r.bottom_y)])
    return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def validate_submission_df(df: pd.DataFrame, expected_columns: list[str]) -> list[str]:
    """Return a list of validation errors (empty = valid)."""
    errors = []
    for col in expected_columns:
        if col not in df.columns:
            errors.append(f"Missing column: {col}")
    for col in ["left_x", "top_y", "right_x", "bottom_y"]:
        if col in df.columns:
            if not all(df[col] == df[col].astype(int)):
                errors.append(f"Non-integer coordinates in {col}")
            if (df[col] < 0).any():
                errors.append(f"Negative coordinates in {col}")
    if "left_x" in df.columns and "right_x" in df.columns:
        if (df["left_x"] >= df["right_x"]).any():
            errors.append("Inverted x coordinates (left_x >= right_x)")
    if "top_y" in df.columns and "bottom_y" in df.columns:
        if (df["top_y"] >= df["bottom_y"]).any():
            errors.append("Inverted y coordinates (top_y >= bottom_y)")
    # Check for duplicate boxes
    if len(df) > 0:
        coord_cols = ["template_image", "left_x", "top_y", "right_x", "bottom_y"]
        present = [c for c in coord_cols if c in df.columns]
        if len(present) == len(coord_cols):
            dupes = df.duplicated(subset=present, keep=False)
            if dupes.any():
                errors.append(f"Duplicate boxes found: {int(dupes.sum())} rows")
    return errors
