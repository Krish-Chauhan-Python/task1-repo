from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest

from pmdm.candidates import Candidate
from pmdm.folds import fold_of, split
from pmdm.oof import discover_complete_oof, validate_fold_artifact
from pmdm.scorer import FEATURE_NAMES, SimpleScorer, label_candidates


def test_fold_of_agrees_with_split():
    for fold in range(5):
        for idx in split(fold)[1]:
            assert fold_of(idx) == fold


def test_duplicate_valid_proposals_are_both_positive():
    candidates = [
        Candidate("train_000", (0, 0, 10, 10), 0.8, "task1_neural"),
        Candidate("train_000", (0, 0, 10, 10), 0.7, "classical"),
    ]
    labels = label_candidates(candidates, np.array([[0, 0, 10, 10]], dtype=np.float32))
    np.testing.assert_array_equal(labels, [1.0, 1.0])


def test_scorer_json_round_trip(tmp_path):
    X = np.vstack([np.zeros(len(FEATURE_NAMES)), np.ones(len(FEATURE_NAMES))]).astype(np.float32)
    scorer = SimpleScorer().fit(X, np.array([0.0, 1.0], dtype=np.float32), epochs=10)
    path = tmp_path / "scorer.json"
    scorer.save(path)
    loaded = SimpleScorer.load(path)
    np.testing.assert_allclose(scorer.predict(X), loaded.predict(X))


def test_unknown_source_is_rejected(tmp_path):
    scorer = SimpleScorer()
    with pytest.raises(ValueError, match="Candidate source"):
        scorer.score_candidates([Candidate("train_000", (0, 0, 2, 2), 0.5, "unknown")], "train", 0, tmp_path)


def test_oof_validation_rejects_wrong_fold_indices(tmp_path):
    path = tmp_path / "fold0_convnext_tiny.npz"
    np.savez_compressed(path, train_000__boxes=np.zeros((0, 4), np.float32), train_000__scores=np.zeros(0, np.float32))
    with pytest.raises(ValueError, match="held-out split"):
        validate_fold_artifact(path, 0)


def test_complete_oof_requires_all_folds(tmp_path):
    with pytest.raises(FileNotFoundError):
        discover_complete_oof(tmp_path)
