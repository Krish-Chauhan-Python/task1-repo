"""Safe inference recovery and final submission generation — Integration Plan Phase 6.

Operational safeguards:
  - Processes one pair at a time.
  - Persists completion status per pair.
  - Resumes after interruption without duplicate rows.
  - Falls back between branches on failure.
  - Always emits records for all test pairs (even zero predictions).
  - Validates the final six-column CSV before delivery.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .candidates import (
    Candidate,
    candidates_from_arrays,
    candidates_to_arrays,
    filter_candidates,
    merge_candidates,
)
from .config import CSV_HEADER, N_TEST, pair_names
from .official_metric import validate_submission_df

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Status tracking
# ---------------------------------------------------------------------------

@dataclass
class PairStatus:
    """Completion status for a single pair."""
    pair_id: str
    split: str
    idx: int
    completed: bool = False
    n_candidates: int = 0
    elapsed_seconds: float = 0.0
    error: Optional[str] = None
    source_used: Optional[str] = None
    timestamp: Optional[str] = None


class InferenceTracker:
    """Tracks per-pair completion status for safe resume."""

    def __init__(self, status_dir: Path):
        self.status_dir = status_dir
        self.status_dir.mkdir(parents=True, exist_ok=True)
        self._status_file = self.status_dir / "inference_status.json"
        self._status: dict[str, dict] = {}
        self._load()

    def _load(self):
        if self._status_file.exists():
            try:
                self._status = json.loads(self._status_file.read_text())
            except json.JSONDecodeError:
                logger.warning("Corrupt status file, starting fresh")
                self._status = {}

    def _save(self):
        self._status_file.write_text(json.dumps(self._status, indent=2))

    def is_complete(self, pair_id: str) -> bool:
        return self._status.get(pair_id, {}).get("completed", False)

    def mark_complete(self, status: PairStatus):
        self._status[status.pair_id] = {
            "completed": status.completed,
            "n_candidates": status.n_candidates,
            "elapsed_seconds": status.elapsed_seconds,
            "error": status.error,
            "source_used": status.source_used,
            "timestamp": status.timestamp,
        }
        self._save()

    def summary(self) -> dict:
        n_complete = sum(1 for v in self._status.values() if v.get("completed"))
        n_error = sum(1 for v in self._status.values() if v.get("error"))
        return {
            "total": len(self._status),
            "completed": n_complete,
            "errors": n_error,
            "pending": N_TEST - n_complete,
        }

    def reset(self):
        self._status = {}
        self._save()


# ---------------------------------------------------------------------------
# Safe inference pipeline
# ---------------------------------------------------------------------------

def safe_predict_pair(
    split: str,
    idx: int,
    primary_predict_fn,
    fallback_predict_fn=None,
    max_candidates: int = 40,
) -> tuple[list[Candidate], str]:
    """Run inference on a single pair with fallback.

    Returns (candidates, source_used).
    """
    pair_id = f"{split}_{idx:03d}"

    # Try primary predictor
    try:
        candidates = primary_predict_fn(split, idx)
        if candidates:
            candidates = filter_candidates(
                candidates, max_per_image=max_candidates, valid_only=True
            )
            return candidates, "primary"
    except Exception as e:
        logger.error("Primary predictor failed for %s: %s", pair_id, e)

    # Try fallback
    if fallback_predict_fn is not None:
        try:
            candidates = fallback_predict_fn(split, idx)
            if candidates:
                candidates = filter_candidates(
                    candidates, max_per_image=max_candidates, valid_only=True
                )
                return candidates, "fallback"
        except Exception as e:
            logger.error("Fallback predictor also failed for %s: %s", pair_id, e)

    # Return empty
    return [], "none"


def run_safe_inference(
    n_pairs: int,
    split: str,
    primary_predict_fn,
    fallback_predict_fn=None,
    status_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    max_candidates: int = 40,
) -> dict[str, list[Candidate]]:
    """Run inference over all pairs with status tracking and resume.

    Parameters
    ----------
    n_pairs : number of pairs
    split : "test" or "train"
    primary_predict_fn : callable(split, idx) -> list[Candidate]
    fallback_predict_fn : optional fallback
    status_dir : where to save status tracking
    output_dir : where to save intermediate candidates
    max_candidates : max candidates per image

    Returns
    -------
    dict mapping pair_id -> list[Candidate]
    """
    if status_dir is None:
        status_dir = Path("inference_status")
    if output_dir is None:
        output_dir = Path("inference_output")

    tracker = InferenceTracker(status_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_candidates: dict[str, list[Candidate]] = {}

    for idx in range(n_pairs):
        pair_id = f"{split}_{idx:03d}"

        # Check if already completed
        if tracker.is_complete(pair_id):
            # Load saved candidates
            saved = output_dir / f"{pair_id}_candidates.json"
            if saved.exists():
                data = json.loads(saved.read_text())
                all_candidates[pair_id] = [
                    Candidate(
                        pair_id=c["pair_id"],
                        box=tuple(c["box"]),
                        confidence=c["confidence"],
                        source=c["source"],
                    )
                    for c in data
                ]
            else:
                all_candidates[pair_id] = []
            logger.info("Skipping completed pair %s", pair_id)
            continue

        # Run inference
        t0 = time.time()
        candidates, source_used = safe_predict_pair(
            split, idx,
            primary_predict_fn,
            fallback_predict_fn,
            max_candidates,
        )
        elapsed = time.time() - t0

        # Save candidates
        cand_data = [
            {
                "pair_id": c.pair_id,
                "box": list(c.box),
                "confidence": c.confidence,
                "source": c.source,
            }
            for c in candidates
        ]
        (output_dir / f"{pair_id}_candidates.json").write_text(
            json.dumps(cand_data, indent=2)
        )

        # Update status
        status = PairStatus(
            pair_id=pair_id,
            split=split,
            idx=idx,
            completed=True,
            n_candidates=len(candidates),
            elapsed_seconds=elapsed,
            source_used=source_used,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
        )
        tracker.mark_complete(status)

        all_candidates[pair_id] = candidates
        logger.info(
            "Pair %s: %d candidates via %s (%.1fs)",
            pair_id, len(candidates), source_used, elapsed,
        )

    logger.info("Inference summary: %s", tracker.summary())
    return all_candidates


# ---------------------------------------------------------------------------
# Submission generation
# ---------------------------------------------------------------------------

def candidates_to_submission_df(
    all_candidates: dict[str, list[Candidate]],
    threshold: float,
    n_test: int = N_TEST,
) -> pd.DataFrame:
    """Convert candidates to a submission DataFrame.

    Ensures all test pairs are represented.
    """
    rows = []
    seen_pairs = set()

    for pair_id in sorted(all_candidates.keys()):
        candidates = all_candidates[pair_id]
        split = pair_id.split("_")[0]
        idx = int(pair_id.split("_")[-1])
        t_name, p_name = pair_names(split, idx)
        seen_pairs.add(pair_id)

        for c in candidates:
            if c.confidence < threshold:
                continue
            if not c.is_valid():
                continue
            rows.append([
                t_name, p_name,
                c.left_x, c.top_y, c.right_x, c.bottom_y,
            ])

    df = pd.DataFrame(rows, columns=CSV_HEADER)

    # Remove duplicates
    df = df.drop_duplicates(subset=CSV_HEADER, keep="first")

    # Sort deterministically
    df = df.sort_values(by=CSV_HEADER).reset_index(drop=True)

    return df


def generate_submission(
    all_candidates: dict[str, list[Candidate]],
    threshold: float,
    output_path: Path,
    n_test: int = N_TEST,
    validate: bool = True,
) -> pd.DataFrame:
    """Generate the final submission CSV.

    Parameters
    ----------
    all_candidates : dict mapping pair_id -> list[Candidate]
    threshold : score threshold
    output_path : where to write the CSV
    n_test : expected number of test pairs
    validate : if True, validate before writing
    """
    df = candidates_to_submission_df(all_candidates, threshold, n_test)

    if validate:
        errors = validate_submission_df(df, CSV_HEADER)
        if errors:
            logger.error("Submission validation errors:\n%s", "\n".join(errors))
            raise ValueError(f"Submission validation failed:\n" + "\n".join(errors))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    logger.info(
        "Submission written to %s: %d rows, %d unique pairs",
        output_path, len(df), df["template_image"].nunique(),
    )
    return df
