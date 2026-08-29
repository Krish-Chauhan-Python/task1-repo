"""Tests for submission validation — Integration Plan Phase 1."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

from pmdm.official_metric import validate_submission_df
from pmdm.config import CSV_HEADER


class TestSubmissionValidation:
    """Test strict submission schema validation."""

    def test_valid_submission(self):
        df = pd.DataFrame([
            ["template/test_template_000.png", "photo/test_photo_000.png", 10, 20, 30, 40],
        ], columns=CSV_HEADER)
        errors = validate_submission_df(df, CSV_HEADER)
        assert errors == []

    def test_missing_column(self):
        df = pd.DataFrame({"template_image": ["a"], "left_x": [1]})
        errors = validate_submission_df(df, CSV_HEADER)
        assert any("Missing column" in e for e in errors)

    def test_negative_coordinates(self):
        df = pd.DataFrame([
            ["t.png", "p.png", -1, 10, 20, 30],
        ], columns=CSV_HEADER)
        errors = validate_submission_df(df, CSV_HEADER)
        assert any("Negative" in e for e in errors)

    def test_inverted_x(self):
        df = pd.DataFrame([
            ["t.png", "p.png", 30, 10, 20, 40],
        ], columns=CSV_HEADER)
        errors = validate_submission_df(df, CSV_HEADER)
        assert any("Inverted x" in e for e in errors)

    def test_inverted_y(self):
        df = pd.DataFrame([
            ["t.png", "p.png", 10, 40, 30, 20],
        ], columns=CSV_HEADER)
        errors = validate_submission_df(df, CSV_HEADER)
        assert any("Inverted y" in e for e in errors)

    def test_duplicate_boxes(self):
        df = pd.DataFrame([
            ["t.png", "p.png", 10, 20, 30, 40],
            ["t.png", "p.png", 10, 20, 30, 40],
        ], columns=CSV_HEADER)
        errors = validate_submission_df(df, CSV_HEADER)
        assert any("Duplicate" in e for e in errors)

    def test_empty_submission(self):
        df = pd.DataFrame(columns=CSV_HEADER)
        errors = validate_submission_df(df, CSV_HEADER)
        assert errors == []


class TestCandidates:
    """Test the candidates module."""

    def test_candidate_creation(self):
        from pmdm.candidates import Candidate

        c = Candidate(
            pair_id="test_001",
            box=(10, 20, 30, 40),
            confidence=0.9,
            source="task1_neural",
        )
        assert c.width == 20
        assert c.height == 20
        assert c.area == 400
        assert c.is_valid()

    def test_invalid_candidate(self):
        from pmdm.candidates import Candidate

        c = Candidate(
            pair_id="test_001",
            box=(30, 20, 10, 40),  # Inverted x
            confidence=0.9,
            source="neural",
        )
        assert not c.is_valid()

    def test_array_roundtrip(self):
        from pmdm.candidates import candidates_from_arrays, candidates_to_arrays

        boxes = np.array([[10, 20, 30, 40], [50, 60, 70, 80]], dtype=np.float32)
        scores = np.array([0.9, 0.7], dtype=np.float32)
        cands = candidates_from_arrays("test_001", boxes, scores, "neural")
        assert len(cands) == 2
        boxes2, scores2 = candidates_to_arrays(cands)
        np.testing.assert_array_equal(boxes2, boxes)
        np.testing.assert_array_almost_equal(scores2, scores)

    def test_filter_by_confidence(self):
        from pmdm.candidates import Candidate, filter_candidates

        cands = [
            Candidate("p", (10, 10, 20, 20), 0.9, "a"),
            Candidate("p", (30, 30, 40, 40), 0.3, "a"),
            Candidate("p", (50, 50, 60, 60), 0.7, "a"),
        ]
        filtered = filter_candidates(cands, min_confidence=0.5)
        assert len(filtered) == 2

    def test_empty_candidates(self):
        from pmdm.candidates import candidates_to_arrays

        boxes, scores = candidates_to_arrays([])
        assert boxes.shape == (0, 4)
        assert scores.shape == (0,)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
