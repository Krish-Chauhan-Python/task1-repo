"""Raw five-fold Task1 neural ensemble: predict dataset pairs or one file pair."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from pmdm.candidates import Candidate, candidates_from_arrays, candidates_to_arrays, filter_candidates
from pmdm.config import CKPT, N_TEST, N_TRAIN, PREP, TRAIN_CSV
from pmdm.decode import wbf
from pmdm.folds import split as fold_split
from pmdm.official_metric import evaluate_global, load_gt_by_index
from pmdm.safe_inference import candidates_to_submission_df


def checkpoint_paths(root: Path, backbone: str) -> list[Path]:
    return [root / f"stage1_fold{fold}_{backbone}" / "best.pt" for fold in range(5)]


def evaluate_oof(oof_dir: Path) -> dict:
    """Evaluate the honest one-held-out-model-per-pair OOF result, not an ensemble."""
    gt = load_gt_by_index(str(TRAIN_CSV))
    candidates: dict[int, list[Candidate]] = {}
    for fold in range(5):
        path = oof_dir / f"fold{fold}_convnext_tiny.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        with np.load(path) as data:
            _, indices = fold_split(fold)
            for idx in indices:
                key = f"train_{idx:03d}"
                # Match the OOF control exactly: arrays are first converted to
                # Candidates (integer coordinates + validity filtering), then
                # passed through the same final WBF as train_scorer.py.
                rows = candidates_from_arrays(key, data[f"{key}__boxes"], data[f"{key}__scores"], "task1_neural")
                candidates[idx] = rows
    best = None
    targets = {f"train_{idx:03d}": gt.get(idx, np.zeros((0, 4), np.float32)) for idx in range(N_TRAIN)}
    for threshold in np.arange(0.05, 0.96, 0.01):
        # Threshold before WBF, exactly as the neural-only scorer's raw OOF
        # control does.  This matters because low-confidence boxes can affect
        # a fused box even if discarded after fusion.
        predictions = {}
        for idx, rows in candidates.items():
            boxes, scores = candidates_to_arrays(filter_candidates(rows, min_confidence=float(threshold)))
            predictions[f"train_{idx:03d}"] = wbf(boxes, scores)
        result = evaluate_global(predictions, targets, float(threshold))
        if best is None or result.f1 > best[1].f1:
            best = (float(threshold), result)
    threshold, result = best
    return {"evaluation": "honest_oof_single_held_out_model_per_pair", "threshold": threshold, **result.summary_dict()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--backbone", default="convnext_tiny")
    parser.add_argument("--checkpoint-root", type=Path, default=CKPT)
    parser.add_argument("--prep-root", type=Path, default=PREP)
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=0.30)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("ensemble_submission.csv"))
    parser.add_argument("--template", type=Path, help="Single arbitrary template image")
    parser.add_argument("--photo", type=Path, help="Single arbitrary photo image")
    parser.add_argument("--prepare-missing", action="store_true", help="Preprocess missing indexed pairs before inference")
    parser.add_argument("--evaluate-oof", action="store_true", help="Report honest OOF performance; does not run models")
    parser.add_argument("--oof-dir", type=Path, default=CKPT / "oof")
    parser.add_argument("--evaluate-train", action="store_true", help="Evaluate all five models on train pairs")
    parser.add_argument("--allow-leaky-evaluation", action="store_true",
                        help="Required with --evaluate-train because four models trained on every pair")
    args = parser.parse_args()

    if args.evaluate_oof:
        print(json.dumps(evaluate_oof(args.oof_dir), indent=2, sort_keys=True))
        return
    if (args.template is None) != (args.photo is None):
        parser.error("--template and --photo must be supplied together")
    if args.evaluate_train and not args.allow_leaky_evaluation:
        parser.error("--evaluate-train is leaky; add --allow-leaky-evaluation to run it")

    # Keep OOF evaluation usable on machines without PyTorch/CUDA: importing the
    # neural predictor loads torch, while this branch only needs saved arrays.
    from pmdm.predictor import RawFiveFoldEnsemblePredictor

    predictor = RawFiveFoldEnsemblePredictor(checkpoint_paths(args.checkpoint_root, args.backbone),
                                              args.backbone, args.device, args.prep_root)
    if args.template is not None:
        candidates = predictor.predict_files(args.template, args.photo, args.batch)
        boxes, scores = candidates_to_arrays(candidates)
        result = {"template": str(args.template), "photo": str(args.photo), "boxes": boxes.tolist(), "scores": scores.tolist(),
                  "kept_at_threshold": int((scores >= args.threshold).sum())}
        args.output.write_text(json.dumps(result, indent=2))
        print(json.dumps({"output": str(args.output), "candidates": len(candidates), "kept": result["kept_at_threshold"]}, indent=2))
        return

    count = args.count if args.count is not None else (N_TRAIN if args.split == "train" else N_TEST)
    limit = N_TRAIN if args.split == "train" else N_TEST
    if not 1 <= count <= limit:
        parser.error(f"--count must be between 1 and {limit} for split={args.split}")
    started = time.time()
    all_candidates, predictions = {}, {}
    for idx in range(count):
        prepared = args.prep_root / args.split / f"{idx:03d}" / "t.png"
        if not prepared.exists():
            if not args.prepare_missing:
                raise FileNotFoundError(f"Missing prepared pair: {prepared}; add --prepare-missing")
            from pmdm.preprocess import preprocess_pair
            preprocess_pair(args.split, idx, out=args.prep_root)
        candidates = predictor.predict(args.split, idx, args.batch)
        all_candidates[f"{args.split}_{idx:03d}"] = candidates
        predictions[f"{args.split}_{idx:03d}"] = candidates_to_arrays(candidates)
        print(f"[ensemble] {idx + 1:03d}/{count} candidates={len(candidates)} elapsed={time.time() - started:.1f}s", flush=True)

    if args.evaluate_train:
        gt = load_gt_by_index(str(TRAIN_CSV))
        targets = {f"train_{idx:03d}": gt.get(idx, np.zeros((0, 4), np.float32)) for idx in range(count)}
        result = evaluate_global(predictions, targets, args.threshold)
        print(json.dumps({"evaluation": "LEAKY_all_five_models_on_training_pairs", "threshold": args.threshold,
                          **result.summary_dict()}, indent=2, sort_keys=True))
        return
    if args.split == "test" and count == N_TEST:
        df = candidates_to_submission_df(all_candidates, args.threshold, N_TEST)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.output, index=False)
        print(json.dumps({"output": str(args.output), "rows": len(df), "pairs": count, "elapsed_seconds": time.time() - started}, indent=2))
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({key: {"boxes": boxes.tolist(), "scores": scores.tolist()}
                                           for key, (boxes, scores) in predictions.items()}, indent=2))
        print(json.dumps({"output": str(args.output), "pairs": count, "elapsed_seconds": time.time() - started}, indent=2))


if __name__ == "__main__":
    main()
