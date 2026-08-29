"""Per-image and global F1 scoring using the official evaluator.

Loads out-of-fold candidates from the archived npz, evaluates against
ground-truth from train.csv, and reports:
  - Global F1 (the competition metric)
  - Per-image F1, precision, recall, TP, FP, FN
  - Error analysis by box size
  - Threshold sweep

Usage:
    set PMDM_DATA=c:\AltairProjects\TestingCyberAI\Task1\PackagingMaterialDifferenceMiningDataset
    python scripts/score_all_images.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from pmdm.official_metric import (  # noqa: E402
    GlobalResult,
    evaluate_global,
    load_gt_by_index,
    load_oof_candidates,
    match_image_strict,
)
from pmdm.config import TRAIN_CSV  # noqa: E402
from pmdm.folds import split as fold_split  # noqa: E402
from pmdm.metric import sweep_threshold  # noqa: E402

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO = Path(__file__).resolve().parents[1]
OOF_NPZ = REPO / "checkpoints" / "oof" / "fold0_convnext_tiny.npz"
OOF_NPZ_ALT = REPO / "runs" / "oof_fold0_candidates.npz"


def npz_key_to_index(key: str) -> int:
    """Extract pair index from npz key like 'train_template_042'."""
    return int(key.split("_")[-1])


def main():
    # Find the npz file
    npz_path = OOF_NPZ if OOF_NPZ.exists() else OOF_NPZ_ALT
    if not npz_path.exists():
        print(f"ERROR: Cannot find OOF npz at {OOF_NPZ} or {OOF_NPZ_ALT}")
        sys.exit(1)
    print(f"Loading OOF candidates from: {npz_path}")

    # Load candidates
    z = np.load(npz_path)
    raw_keys = sorted({k.split("__")[0] for k in z.files})
    print(f"Found {len(raw_keys)} image pairs in npz\n")

    # Load ground truth
    csv_path = TRAIN_CSV
    if not csv_path.exists():
        import os
        alt = os.environ.get("PMDM_DATA", "")
        if alt:
            csv_path = Path(alt) / "train" / "train.csv"
    gt_by_idx = load_gt_by_index(str(csv_path))
    print(f"Loaded ground truth: {sum(len(v) for v in gt_by_idx.values())} boxes across {len(gt_by_idx)} images\n")

    # Get fold-0 validation indices
    _, val_indices = fold_split(0)
    print(f"Fold 0 validation indices ({len(val_indices)} pairs): {val_indices}\n")

    # Build candidates dict keyed by index
    candidates_by_idx: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for key in raw_keys:
        idx = npz_key_to_index(key)
        boxes = z[f"{key}__boxes"].astype(np.float32)
        scores = z[f"{key}__scores"].astype(np.float32)
        candidates_by_idx[idx] = (boxes, scores)

    # -----------------------------------------------------------------------
    # 1. Threshold sweep to find optimal threshold
    # -----------------------------------------------------------------------
    print("=" * 70)
    print("THRESHOLD SWEEP")
    print("=" * 70)

    # Convert to format expected by sweep
    sweep_cands = {}
    sweep_gt = {}
    for idx in val_indices:
        key = f"train_template_{idx:03d}"
        if idx in candidates_by_idx:
            sweep_cands[key] = candidates_by_idx[idx]
        if idx in gt_by_idx:
            sweep_gt[key] = gt_by_idx[idx]

    best_thr, best_result = sweep_threshold(sweep_cands, sweep_gt)
    print(f"  Best threshold: {best_thr:.2f}")
    print(f"  TP={best_result['tp']}  FP={best_result['fp']}  FN={best_result['fn']}")
    print(f"  Precision={best_result['precision']:.4f}  Recall={best_result['recall']:.4f}  F1={best_result['f1']:.4f}")
    print()

    # -----------------------------------------------------------------------
    # 2. Global F1 at the optimal threshold using official evaluator
    # -----------------------------------------------------------------------
    print("=" * 70)
    print("OFFICIAL GLOBAL F1 EVALUATION (threshold={:.2f})".format(best_thr))
    print("=" * 70)

    pred_by_key: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    gt_by_key: dict[str, np.ndarray] = {}
    for idx in val_indices:
        key = f"train_template_{idx:03d}"
        if idx in candidates_by_idx:
            pred_by_key[key] = candidates_by_idx[idx]
        if idx in gt_by_idx:
            gt_by_key[key] = gt_by_idx[idx]

    global_result = evaluate_global(pred_by_key, gt_by_key, score_threshold=best_thr)
    print(f"\n  Global TP={global_result.tp}  FP={global_result.fp}  FN={global_result.fn}")
    print(f"  Global Precision = {global_result.precision:.4f}")
    print(f"  Global Recall    = {global_result.recall:.4f}")
    print(f"  Global F1        = {global_result.f1:.4f}")
    print()

    # -----------------------------------------------------------------------
    # 3. Per-image F1 breakdown
    # -----------------------------------------------------------------------
    print("=" * 70)
    print("PER-IMAGE F1 BREAKDOWN")
    print("=" * 70)
    print(f"{'Image':<30s} {'TP':>4s} {'FP':>4s} {'FN':>4s} {'Prec':>7s} {'Recall':>7s} {'F1':>7s} {'MeanIoU':>8s} {'#Pred':>6s} {'#GT':>5s}")
    print("-" * 100)

    sorted_results = sorted(global_result.image_results, key=lambda r: r.f1)
    for ir in sorted_results:
        print(f"{ir.pair_key:<30s} {ir.tp:4d} {ir.fp:4d} {ir.fn:4d} "
              f"{ir.precision:7.3f} {ir.recall:7.3f} {ir.f1:7.3f} "
              f"{ir.mean_iou:8.3f} {ir.n_pred:6d} {ir.n_gt:5d}")

    print("-" * 100)
    print(f"{'GLOBAL':<30s} {global_result.tp:4d} {global_result.fp:4d} {global_result.fn:4d} "
          f"{global_result.precision:7.3f} {global_result.recall:7.3f} {global_result.f1:7.3f}")
    print()

    # -----------------------------------------------------------------------
    # 4. Worst images analysis
    # -----------------------------------------------------------------------
    print("=" * 70)
    print("WORST PERFORMING IMAGES (by F1)")
    print("=" * 70)
    for ir in sorted_results[:10]:
        print(f"  {ir.pair_key}: F1={ir.f1:.3f} (TP={ir.tp}, FP={ir.fp}, FN={ir.fn}, "
              f"GT={ir.n_gt})")
    print()

    # -----------------------------------------------------------------------
    # 5. Per-image error analysis: by box size
    # -----------------------------------------------------------------------
    print("=" * 70)
    print("ERROR ANALYSIS BY BOX SIZE")
    print("=" * 70)

    SIZE_BINS = [(0, 12, "<12px"), (12, 24, "12-24px"), (24, 10**9, ">24px")]

    for idx in val_indices:
        if idx not in candidates_by_idx or idx not in gt_by_idx:
            continue
        boxes, scores = candidates_by_idx[idx]
        # Apply threshold
        keep = scores >= best_thr
        boxes_thr = boxes[keep]
        gt_boxes = gt_by_idx[idx]

    # Aggregate across all val images
    all_best_iou = []
    all_sizes = []
    for idx in val_indices:
        if idx not in gt_by_idx:
            continue
        gt_boxes = gt_by_idx[idx]
        if idx in candidates_by_idx:
            boxes, scores = candidates_by_idx[idx]
            keep = scores >= best_thr
            boxes_thr = boxes[keep]
        else:
            boxes_thr = np.zeros((0, 4), np.float32)

        from pmdm.official_metric import iou_matrix as iou_mat
        m = iou_mat(boxes_thr, gt_boxes) if len(boxes_thr) and len(gt_boxes) else np.zeros((len(boxes_thr), len(gt_boxes)))
        for j in range(len(gt_boxes)):
            best = float(m[:, j].max()) if m.size and m.shape[0] > 0 else 0.0
            all_best_iou.append(best)
            all_sizes.append(max(gt_boxes[j][2] - gt_boxes[j][0], gt_boxes[j][3] - gt_boxes[j][1]))

    all_best_iou = np.array(all_best_iou)
    all_sizes = np.array(all_sizes)

    print(f"\n  Total GT boxes in validation: {len(all_best_iou)}")
    print(f"  Matched at IoU >= 0.5:      {int((all_best_iou >= 0.5).sum())}")
    print(f"  Proposed but IoU < 0.5:     {int(((all_best_iou > 0) & (all_best_iou < 0.5)).sum())}")
    print(f"  Never proposed (IoU == 0):  {int((all_best_iou == 0).sum())}")
    print(f"  Recall ceiling (perfect boxes): {float((all_best_iou > 0).mean()):.4f}")
    print()

    print(f"  {'Size Bin':<12s} {'Count':>6s} {'Match Rate':>11s} {'Never Proposed':>15s}")
    print(f"  {'-'*12} {'-'*6} {'-'*11} {'-'*15}")
    for lo, hi, name in SIZE_BINS:
        mask = (all_sizes >= lo) & (all_sizes < hi)
        if not mask.sum():
            continue
        match_rate = float((all_best_iou[mask] >= 0.5).mean())
        never = int((all_best_iou[mask] == 0).sum())
        print(f"  {name:<12s} {int(mask.sum()):6d} {match_rate:11.3f} {never:15d}")

    print()

    # -----------------------------------------------------------------------
    # 6. Summary
    # -----------------------------------------------------------------------
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    n_perfect = sum(1 for ir in global_result.image_results if ir.f1 == 1.0)
    n_zero = sum(1 for ir in global_result.image_results if ir.f1 == 0.0)
    f1s = [ir.f1 for ir in global_result.image_results]
    print(f"  Images scored:       {len(global_result.image_results)}")
    print(f"  Perfect F1 (=1.0):   {n_perfect}")
    print(f"  Zero F1 (=0.0):      {n_zero}")
    print(f"  Mean per-image F1:   {np.mean(f1s):.4f}")
    print(f"  Median per-image F1: {np.median(f1s):.4f}")
    print(f"  Min per-image F1:    {np.min(f1s):.4f}")
    print(f"  Max per-image F1:    {np.max(f1s):.4f}")
    print(f"  Std per-image F1:    {np.std(f1s):.4f}")
    print(f"  ---")
    print(f"  GLOBAL F1:           {global_result.f1:.4f}")
    print(f"  Threshold used:      {best_thr:.2f}")
    print()


if __name__ == "__main__":
    main()
