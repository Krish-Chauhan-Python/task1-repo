"""Cross-fit a neural-only or neural + classical candidate scorer from five OOF artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from pmdm.candidates import Candidate, candidates_from_arrays, candidates_to_arrays, filter_candidates
from pmdm.classical_branch import ClassicalBranch
from pmdm.config import CKPT, PREP, TRAIN_CSV
from pmdm.decode import wbf
from pmdm.folds import fold_of
from pmdm.official_metric import evaluate_global, iou_matrix, load_gt_by_index, match_image_strict
from pmdm.oof import discover_complete_oof, sha256_file
from pmdm.scorer import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, SimpleScorer, build_feature_matrix, label_candidates

REPO = Path(__file__).resolve().parents[1]
GRID = np.arange(0.05, 0.96, 0.01)


def load_neural(artifacts) -> dict[int, list[Candidate]]:
    output: dict[int, list[Candidate]] = {}
    for artifact in artifacts:
        with np.load(artifact.path) as data:
            for idx in artifact.indices:
                key = f"train_{idx:03d}"
                output[idx] = candidates_from_arrays(key, data[f"{key}__boxes"], data[f"{key}__scores"], "task1_neural")
    return output


def load_classical(prep_root: Path, cache_path: Path) -> dict[int, list[Candidate]]:
    if cache_path.exists():
        print(f"[classical] loading cached candidates: {cache_path}", flush=True)
        with np.load(cache_path) as data:
            return {idx: candidates_from_arrays(f"train_{idx:03d}", data[f"train_{idx:03d}__boxes"],
                                                data[f"train_{idx:03d}__scores"], "classical")
                    for idx in range(200)}
    print("[classical] generating candidates for 200 training pairs", flush=True)
    branch = ClassicalBranch(prep_root=prep_root)
    rows = {}
    for idx in range(200):
        rows[idx] = branch.predict("train", idx)
        if idx % 10 == 0 or idx == 199:
            print(f"[classical] pair {idx + 1:03d}/200 candidates={len(rows[idx])}", flush=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"train_{idx:03d}__boxes": candidates_to_arrays(candidates)[0] for idx, candidates in rows.items()}
    arrays.update({f"train_{idx:03d}__scores": candidates_to_arrays(candidates)[1] for idx, candidates in rows.items()})
    np.savez_compressed(cache_path, **arrays)
    return rows


def combine(neural: dict[int, list[Candidate]], classical: dict[int, list[Candidate]]) -> dict[int, list[Candidate]]:
    return {idx: [*neural[idx], *classical[idx]] for idx in range(200)}


def matrix_and_labels(indices, candidates, gt, prep_root, label: str = "features"):
    matrices, labels = [], []
    for position, idx in enumerate(indices, start=1):
        rows = candidates[idx]
        if rows:
            matrices.append(build_feature_matrix(rows, "train", idx, prep_root))
            labels.append(label_candidates(rows, gt.get(idx, np.zeros((0, 4), np.float32))))
        if position % 20 == 0 or position == len(indices):
            print(f"[{label}] pairs {position:03d}/{len(indices):03d}", flush=True)
    return (np.vstack(matrices) if matrices else np.zeros((0, len(FEATURE_NAMES)), np.float32),
            np.concatenate(labels) if labels else np.zeros(0, np.float32))


def fused_predictions(candidates, threshold: float) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    predictions = {}
    for idx, rows in candidates.items():
        kept = filter_candidates(rows, min_confidence=threshold)
        boxes, scores = candidates_to_arrays(kept)
        predictions[f"train_{idx:03d}"] = wbf(boxes, scores)
    return predictions


def gt_by_key(gt):
    return {f"train_{idx:03d}": boxes for idx, boxes in gt.items()}


def sweep(candidates, gt, label: str):
    best = None
    targets = gt_by_key(gt)
    for threshold in GRID:
        result = evaluate_global(fused_predictions(candidates, float(threshold)), targets)
        if best is None or result.f1 > best[1].f1:
            best = (float(threshold), result)
    threshold, result = best
    print(f"[{label}] best threshold={threshold:.2f} tp={result.tp} fp={result.fp} fn={result.fn} "
          f"precision={result.precision:.4f} recall={result.recall:.4f} f1={result.f1:.4f}", flush=True)
    return best


def small_box_recall(predictions, gt, side: int = 12) -> float:
    matched = total = 0
    for idx, gt_boxes in gt.items():
        small = np.asarray([box for box in gt_boxes if max(box[2] - box[0], box[3] - box[1]) < side], dtype=np.float32)
        if not len(small):
            continue
        boxes, scores = predictions.get(f"train_{idx:03d}", (np.zeros((0, 4), np.float32), np.zeros(0, np.float32)))
        result = match_image_strict(boxes, small, scores)
        matched += result["tp"]
        total += len(small)
    return matched / max(1, total)


def summary(result):
    return {**result.summary_dict(), "small_box_recall": None}


def write_artifacts(out: Path, scorer: SimpleScorer, threshold: float, report: dict, artifacts) -> None:
    out.mkdir(parents=True, exist_ok=True)
    scorer.save(out / "scorer.json")
    (out / "feature_schema.json").write_text(json.dumps({"version": FEATURE_SCHEMA_VERSION, "features": FEATURE_NAMES}, indent=2))
    (out / "threshold.json").write_text(json.dumps({"pre_wbf_threshold": threshold}, indent=2))
    manifest = {"oof_artifacts": [{"fold": a.fold, "path": str(a.path), "sha256": sha256_file(a.path)} for a in artifacts],
                "feature_schema_version": FEATURE_SCHEMA_VERSION, "model": "logistic", "adopted": report["adopted"]}
    (out / "training_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    (out / "crossfit_metrics.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    lines = [f"{sha256_file(path)}  {path.name}" for path in sorted(out.glob("*.json"))]
    (out / "checksums.sha256").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oof-dir", type=Path, default=CKPT / "oof")
    parser.add_argument("--prep-root", type=Path, default=PREP)
    parser.add_argument("--output-dir", type=Path, default=CKPT / "scorer")
    parser.add_argument("--classical-cache", type=Path, default=None)
    parser.add_argument("--neural-only", action="store_true",
                        help="Use only leakage-safe neural OOF candidates; do not generate or load classical candidates")
    parser.add_argument("--min-f1-gain", type=float, default=0.005)
    parser.add_argument("--max-small-box-recall-drop", type=float, default=0.02)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--progress-every", type=int, default=25)
    args = parser.parse_args()
    started = time.time()
    artifacts = discover_complete_oof(args.oof_dir)
    print("[oof] validated five artifacts:", flush=True)
    for artifact in artifacts:
        print(f"[oof] fold={artifact.fold} pairs={len(artifact.indices)} path={artifact.path}", flush=True)
    if not args.prep_root.exists():
        raise FileNotFoundError(f"Prepared pairs are required: {args.prep_root}")
    gt = load_gt_by_index(str(TRAIN_CSV))
    neural = load_neural(artifacts)
    classical = {} if args.neural_only else load_classical(
        args.prep_root, args.classical_cache or args.oof_dir / "classical_all.npz"
    )
    candidates = neural if args.neural_only else combine(neural, classical)
    neural_count = sum(len(rows) for rows in neural.values())
    classical_count = sum(len(rows) for rows in classical.values()) if classical else 0
    mode = "neural-only" if args.neural_only else "neural+classical"
    print(f"[dataset] mode={mode} pairs=200 neural_candidates={neural_count} "
          f"classical_candidates={classical_count} total={neural_count + classical_count}", flush=True)

    crossfit: dict[int, list[Candidate]] = {}
    fold_reports = {}
    for fold in range(5):
        train_indices = [idx for idx in range(200) if fold_of(idx) != fold]
        valid_indices = [idx for idx in range(200) if fold_of(idx) == fold]
        print(f"\n[crossfit fold {fold}] train_pairs={len(train_indices)} valid_pairs={len(valid_indices)}", flush=True)
        X, y = matrix_and_labels(train_indices, candidates, gt, args.prep_root, f"fold {fold} train features")
        print(f"[crossfit fold {fold}] rows={len(X)} positives={int(y.sum())} negatives={int(len(y) - y.sum())}", flush=True)
        scorer = SimpleScorer().fit(X, y, epochs=args.epochs, verbose=True,
                                    progress_every=args.progress_every, progress_prefix=f"crossfit fold {fold}")
        rows = {}
        for idx in valid_indices:
            rows[idx] = scorer.score_candidates(candidates[idx], "train", idx, args.prep_root)
        crossfit.update(rows)
        _, fold_result = sweep(rows, {idx: gt.get(idx, np.zeros((0, 4), np.float32)) for idx in valid_indices},
                               f"crossfit fold {fold} validation")
        fold_reports[str(fold)] = {"train_rows": int(len(X)), "positive_rows": int(y.sum()),
                                   "validation_pairs": len(valid_indices), **summary(fold_result)}
    print("\n[global] selecting thresholds across cross-fitted predictions", flush=True)
    scored_threshold, scored_result = sweep(crossfit, gt, "scored fusion")
    scored_predictions = fused_predictions(crossfit, scored_threshold)
    scored_small = small_box_recall(scored_predictions, gt)
    raw_label = "neural raw control" if args.neural_only else "unscored fusion"
    raw_threshold, raw_result = sweep(candidates, gt, raw_label)
    raw_predictions = fused_predictions(candidates, raw_threshold)
    raw_small = small_box_recall(raw_predictions, gt)
    neural_threshold, neural_result = sweep(neural, gt, "neural raw")
    baseline_f1 = max(raw_result.f1, neural_result.f1)
    adopted = scored_result.f1 >= baseline_f1 + args.min_f1_gain and scored_small >= raw_small - args.max_small_box_recall_drop
    report = {
        "adopted": adopted, "mode": mode,
        "gate": {"min_f1_gain": args.min_f1_gain, "max_small_box_recall_drop": args.max_small_box_recall_drop},
        "neural_raw": {**summary(neural_result), "threshold": neural_threshold},
        "unscored_fusion": {**summary(raw_result), "threshold": raw_threshold, "small_box_recall": raw_small},
        "scored_fusion": {**summary(scored_result), "pre_wbf_threshold": scored_threshold, "small_box_recall": scored_small},
        "folds": fold_reports,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if not adopted:
        print(f"[gate] REJECTED gain={scored_result.f1 - baseline_f1:+.4f} "
              f"small_box_delta={scored_small - raw_small:+.4f}; no production scorer artifact was written.", flush=True)
        return
    print(f"[gate] ACCEPTED gain={scored_result.f1 - baseline_f1:+.4f} "
          f"small_box_delta={scored_small - raw_small:+.4f}", flush=True)
    X, y = matrix_and_labels(range(200), candidates, gt, args.prep_root, "final train features")
    print(f"[final fit] rows={len(X)} positives={int(y.sum())} negatives={int(len(y) - y.sum())}", flush=True)
    final_scorer = SimpleScorer().fit(X, y, epochs=args.epochs, verbose=True,
                                      progress_every=args.progress_every, progress_prefix="final scorer")
    write_artifacts(args.output_dir, final_scorer, scored_threshold, report, artifacts)
    print(f"[complete] wrote production scorer to {args.output_dir} elapsed={time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
