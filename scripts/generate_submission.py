"""Generate the final competition submission — Integration Plan Phase 6.

End-to-end pipeline:
  1. Load the trained model
  2. Run inference on all test pairs with safe recovery
  3. Apply threshold
  4. Validate the submission
  5. Write the final CSV

Usage:
    set PMDM_DATA=c:\\AltairProjects\\TestingCyberAI\\Task1\\PackagingMaterialDifferenceMiningDataset
    set PMDM_CKPT=c:\\AltairProjects\\TestingCyberAI\\task1-repo\\checkpoints
    python scripts/generate_submission.py --threshold 0.31
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from pmdm.config import CKPT, N_TEST, pair_names  # noqa: E402
from pmdm.safe_inference import (  # noqa: E402
    generate_submission,
    run_safe_inference,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Generate final submission CSV")
    parser.add_argument("--threshold", type=float, default=0.31,
                        help="Score threshold from OOF sweep")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to model checkpoint")
    parser.add_argument("--folds", default="0",
                        help="Comma-separated checkpoint folds; scorer mode normally uses 0,1,2,3,4")
    parser.add_argument("--scorer", default="none",
                        help="Path to scorer.json, 'auto' for checkpoints/scorer/scorer.json, or 'none'")
    parser.add_argument("--no-classical", action="store_true",
                        help="Disable the classical candidate source in scorer mode")
    parser.add_argument("--backbone", type=str, default="convnext_tiny")
    parser.add_argument("--output", type=str, default=str(REPO / "submission.csv"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--status-dir", type=str,
                        default=str(REPO / "inference_status"))
    parser.add_argument("--resume", action="store_true",
                        help="Resume from previous run")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate pipeline without writing submission")
    args = parser.parse_args()

    # Resolve checkpoint
    ckpt_path = args.checkpoint
    if ckpt_path is None:
        ckpt_path = REPO / "checkpoints" / f"stage1_fold0_{args.backbone}" / "best.pt"
    else:
        ckpt_path = Path(ckpt_path)

    if not ckpt_path.exists():
        logger.error("Checkpoint not found: %s", ckpt_path)
        sys.exit(1)

    logger.info("Checkpoint: %s", ckpt_path)
    logger.info("Threshold: %.2f", args.threshold)
    logger.info("Device: %s", args.device)

    # Check if we have GPU available
    try:
        import torch
        if args.device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA not available, falling back to CPU")
            args.device = "cpu"
    except ImportError:
        logger.warning("torch not available for device check")

    import os
    work_dir = os.environ.get("PMDM_WORK", str(REPO / "work"))
    prep_root = Path(work_dir) / "prep"

    scorer_path = (REPO / "checkpoints" / "scorer" / "scorer.json"
                   if args.scorer == "auto" else Path(args.scorer)) if args.scorer != "none" else None
    fallback_fn = None
    submission_threshold = args.threshold
    if scorer_path is not None:
        try:
            from pmdm.predictor import ScoredEnsemblePredictor
            from pmdm.scorer import SimpleScorer
            scorer = SimpleScorer.load(scorer_path)
            threshold_state = json.loads(scorer_path.with_name("threshold.json").read_text())
            scorer_threshold = float(threshold_state["pre_wbf_threshold"])
            folds = [int(value) for value in args.folds.split(",") if value.strip()]
            paths = [REPO / "checkpoints" / f"stage1_fold{fold}_{args.backbone}" / "best.pt" for fold in folds]
            missing = [str(path) for path in paths if not path.exists()]
            if missing:
                raise FileNotFoundError("Missing ensemble checkpoints: " + ", ".join(missing))
            predictor = ScoredEnsemblePredictor(paths, scorer, scorer_threshold, args.backbone,
                                                args.device, prep_root, not args.no_classical)
            submission_threshold = 0.0
            logger.info("Using scorer %s with pre-WBF threshold %.3f", scorer_path, scorer_threshold)
        except Exception as exc:
            logger.warning("Scorer unavailable (%s); falling back to raw confidence", exc)
            scorer_path = None
    if scorer_path is None:
        from pmdm.predictor import Task1Predictor
        predictor = Task1Predictor(checkpoint_path=ckpt_path, backbone=args.backbone,
                                   device=args.device, prep_root=prep_root)
        if prep_root.exists():
            from pmdm.classical_branch import ClassicalBranch
            fallback_fn = ClassicalBranch(prep_root=prep_root).predict

    def primary_predict(split, idx):
        return predictor.predict(split, idx)

    # Status directory
    status_dir = Path(args.status_dir)
    if not args.resume:
        # Clear old status
        if status_dir.exists():
            import shutil
            shutil.rmtree(status_dir)

    # Run safe inference
    logger.info("Starting inference on %d test pairs...", N_TEST)
    all_candidates = run_safe_inference(
        n_pairs=N_TEST,
        split="test",
        primary_predict_fn=primary_predict,
        fallback_predict_fn=fallback_fn,
        status_dir=status_dir,
        output_dir=status_dir / "candidates",
    )

    if args.dry_run:
        logger.info("Dry run complete. %d pairs processed.", len(all_candidates))
        total_cands = sum(len(v) for v in all_candidates.values())
        logger.info("Total candidates: %d", total_cands)
        return

    # Generate submission
    output_path = Path(args.output)
    df = generate_submission(
        all_candidates=all_candidates,
        threshold=submission_threshold,
        output_path=output_path,
        n_test=N_TEST,
        validate=True,
    )

    logger.info("Submission written to: %s", output_path)
    logger.info("Total rows: %d", len(df))
    logger.info("Unique pairs: %d", df["template_image"].nunique())
    logger.info("Avg boxes per pair: %.1f",
                len(df) / max(1, df["template_image"].nunique()))


if __name__ == "__main__":
    main()
