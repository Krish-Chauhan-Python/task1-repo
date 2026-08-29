"""Evaluate neural, classical, and combined branches — Integration Plan Phase 5.

Three controlled evaluations:
  1. Task1 neural branch alone
  2. Classical branch alone  
  3. Union of both with conservative duplicate merging

Usage:
    set PMDM_DATA=c:\\AltairProjects\\TestingCyberAI\\Task1\\PackagingMaterialDifferenceMiningDataset
    python scripts/evaluate_branches.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from pmdm.candidates import (  # noqa: E402
    candidates_from_arrays,
    candidates_to_arrays,
    filter_candidates,
    merge_candidates,
)
from pmdm.config import TRAIN_CSV  # noqa: E402
from pmdm.folds import split as fold_split  # noqa: E402
from pmdm.official_metric import (  # noqa: E402
    evaluate_global,
    load_gt_by_index,
    load_oof_candidates,
)
from pmdm.metric import sweep_threshold  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OOF_NPZ = REPO / "checkpoints" / "oof" / "fold0_convnext_tiny.npz"


def npz_key_to_index(key: str) -> int:
    return int(key.split("_")[-1])


def main():
    # Load ground truth
    csv_path = TRAIN_CSV
    if not csv_path.exists():
        import os
        alt = os.environ.get("PMDM_DATA", "")
        if alt:
            csv_path = Path(alt) / "train" / "train.csv"
    gt_by_idx = load_gt_by_index(str(csv_path))

    # Load neural predictions
    npz_path = OOF_NPZ
    if not npz_path.exists():
        npz_path = REPO / "runs" / "oof_fold0_candidates.npz"
    z = np.load(npz_path)
    raw_keys = sorted({k.split("__")[0] for k in z.files})

    _, val_indices = fold_split(0)

    neural_cands_by_idx = {}
    for key in raw_keys:
        idx = npz_key_to_index(key)
        boxes = z[f"{key}__boxes"].astype(np.float32)
        scores = z[f"{key}__scores"].astype(np.float32)
        neural_cands_by_idx[idx] = (boxes, scores)

    # Check if preprocessed data exists for classical branch
    import os
    work_dir = os.environ.get("PMDM_WORK", str(REPO / "work"))
    prep_root = Path(work_dir) / "prep"

    has_classical = False
    if prep_root and prep_root.exists():
        has_classical = True
        print(f"Preprocessed data found at: {prep_root}")
    else:
        print("No preprocessed data found — classical branch evaluation skipped.")
        print("Run preprocessing first to enable classical branch evaluation.")
        print()

    # -----------------------------------------------------------------------
    # Evaluation 1: Neural branch alone
    # -----------------------------------------------------------------------
    print("=" * 70)
    print("EVALUATION 1: TASK1 NEURAL BRANCH ALONE")
    print("=" * 70)

    sweep_cands = {}
    sweep_gt = {}
    for idx in val_indices:
        key = f"train_template_{idx:03d}"
        if idx in neural_cands_by_idx:
            sweep_cands[key] = neural_cands_by_idx[idx]
        if idx in gt_by_idx:
            sweep_gt[key] = gt_by_idx[idx]

    best_thr, best_result = sweep_threshold(sweep_cands, sweep_gt)
    print(f"  Threshold: {best_thr:.2f}")
    print(f"  TP={best_result['tp']}  FP={best_result['fp']}  FN={best_result['fn']}")
    print(f"  Precision={best_result['precision']:.4f}  Recall={best_result['recall']:.4f}")
    print(f"  F1={best_result['f1']:.4f}")
    print()

    # -----------------------------------------------------------------------
    # Evaluation 2: Classical branch alone (if available)
    # -----------------------------------------------------------------------
    if has_classical:
        print("=" * 70)
        print("EVALUATION 2: CLASSICAL BRANCH ALONE")
        print("=" * 70)

        from pmdm.classical_branch import ClassicalBranch

        classical = ClassicalBranch(prep_root=prep_root)
        classical_cands = {}
        for idx in val_indices:
            key = f"train_template_{idx:03d}"
            try:
                cands = classical.predict("train", idx)
                if cands:
                    boxes, scores = candidates_to_arrays(cands)
                    classical_cands[key] = (boxes, scores)
                else:
                    classical_cands[key] = (
                        np.zeros((0, 4), np.float32),
                        np.zeros(0, np.float32),
                    )
            except Exception as e:
                print(f"  Warning: classical failed for idx={idx}: {e}")
                classical_cands[key] = (
                    np.zeros((0, 4), np.float32),
                    np.zeros(0, np.float32),
                )

        cl_thr, cl_result = sweep_threshold(classical_cands, sweep_gt)
        print(f"  Threshold: {cl_thr:.2f}")
        print(f"  TP={cl_result['tp']}  FP={cl_result['fp']}  FN={cl_result['fn']}")
        print(f"  Precision={cl_result['precision']:.4f}  Recall={cl_result['recall']:.4f}")
        print(f"  F1={cl_result['f1']:.4f}")
        print()

        # -------------------------------------------------------------------
        # Evaluation 3: Combined with conservative merge
        # -------------------------------------------------------------------
        print("=" * 70)
        print("EVALUATION 3: COMBINED (NEURAL + CLASSICAL) WITH CONSERVATIVE MERGE")
        print("=" * 70)

        combined_cands = {}
        for idx in val_indices:
            key = f"train_template_{idx:03d}"
            pair_id = f"train_{idx:03d}"

            # Get neural candidates
            neural_list = []
            if idx in neural_cands_by_idx:
                boxes, scores = neural_cands_by_idx[idx]
                keep = scores >= best_thr
                neural_list = candidates_from_arrays(pair_id, boxes[keep], scores[keep], "task1_neural")

            # Get classical candidates
            classical_list = []
            if key in classical_cands:
                boxes, scores = classical_cands[key]
                keep = scores >= cl_thr
                classical_list = candidates_from_arrays(pair_id, boxes[keep], scores[keep], "classical")

            # Merge
            merged = merge_candidates(neural_list, classical_list, iou_threshold=0.5)
            if merged:
                boxes, scores = candidates_to_arrays(merged)
                combined_cands[key] = (boxes, scores)
            else:
                combined_cands[key] = (
                    np.zeros((0, 4), np.float32),
                    np.zeros(0, np.float32),
                )

        # Re-sweep on combined
        cb_thr, cb_result = sweep_threshold(combined_cands, sweep_gt)
        print(f"  Threshold: {cb_thr:.2f}")
        print(f"  TP={cb_result['tp']}  FP={cb_result['fp']}  FN={cb_result['fn']}")
        print(f"  Precision={cb_result['precision']:.4f}  Recall={cb_result['recall']:.4f}")
        print(f"  F1={cb_result['f1']:.4f}")
        print()

        # -------------------------------------------------------------------
        # Comparison
        # -------------------------------------------------------------------
        print("=" * 70)
        print("COMPARISON SUMMARY")
        print("=" * 70)
        print(f"  {'Branch':<30s} {'F1':>7s} {'Precision':>10s} {'Recall':>8s}")
        print(f"  {'-'*30} {'-'*7} {'-'*10} {'-'*8}")
        print(f"  {'Neural (Task1)':<30s} {best_result['f1']:7.4f} {best_result['precision']:10.4f} {best_result['recall']:8.4f}")
        print(f"  {'Classical':<30s} {cl_result['f1']:7.4f} {cl_result['precision']:10.4f} {cl_result['recall']:8.4f}")
        print(f"  {'Combined (merge)':<30s} {cb_result['f1']:7.4f} {cb_result['precision']:10.4f} {cb_result['recall']:8.4f}")
        print()

        delta = cb_result['f1'] - best_result['f1']
        if delta > 0:
            print(f"  Combined improves global F1 by +{delta:.4f}")
        else:
            print(f"  Combined does NOT improve F1 (delta={delta:.4f})")
            print("  Recommendation: retain classical branch only as fallback")
    else:
        print("=" * 70)
        print("EVALUATIONS 2 & 3 SKIPPED (no preprocessed data)")
        print("=" * 70)
        print("  To enable classical branch evaluation, run preprocessing first:")
        print("  PMDM_WORK=/tmp/pmdm_work python scripts/train_local.py --preprocess-only")
    print()


if __name__ == "__main__":
    main()
