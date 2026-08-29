"""Tests for the official F1 evaluator — Integration Plan Phase 1.

Golden fixtures for:
  - IoU exactly equal to 0.5
  - One-to-one matching
  - Global aggregation
  - Empty predictions
  - Score-ordered matching
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest

from pmdm.official_metric import (
    GlobalResult,
    evaluate_global,
    iou_matrix,
    match_image_strict,
)


class TestIoU:
    """Test IoU matrix computation."""

    def test_identical_boxes(self):
        box = np.array([[10, 10, 20, 20]], dtype=np.float32)
        result = iou_matrix(box, box)
        assert result.shape == (1, 1)
        np.testing.assert_almost_equal(result[0, 0], 1.0)

    def test_no_overlap(self):
        pred = np.array([[0, 0, 10, 10]], dtype=np.float32)
        gt = np.array([[20, 20, 30, 30]], dtype=np.float32)
        result = iou_matrix(pred, gt)
        assert result[0, 0] == 0.0

    def test_exact_half_overlap(self):
        """Two boxes that share exactly half area -> IoU = 1/3."""
        pred = np.array([[0, 0, 10, 10]], dtype=np.float32)
        gt = np.array([[5, 0, 15, 10]], dtype=np.float32)
        # Intersection: 5*10 = 50, Union: 100+100-50 = 150
        result = iou_matrix(pred, gt)
        np.testing.assert_almost_equal(result[0, 0], 50.0 / 150.0, decimal=5)

    def test_iou_exactly_0_5(self):
        """Golden test: IoU exactly 0.5 at the threshold boundary.
        
        Two boxes: pred=[0,0,10,10] area=100, gt=[0,0,10,20] area=200.
        Intersection=[0,0,10,10] area=100. Union=100+200-100=200.
        IoU = 100/200 = 0.5 exactly.
        """
        pred = np.array([[0, 0, 10, 10]], dtype=np.float32)
        gt = np.array([[0, 0, 10, 20]], dtype=np.float32)
        result = iou_matrix(pred, gt)
        np.testing.assert_almost_equal(result[0, 0], 0.5, decimal=10)

    def test_empty_inputs(self):
        empty = np.zeros((0, 4), dtype=np.float32)
        box = np.array([[0, 0, 10, 10]], dtype=np.float32)
        assert iou_matrix(empty, box).shape == (0, 1)
        assert iou_matrix(box, empty).shape == (1, 0)
        assert iou_matrix(empty, empty).shape == (0, 0)

    def test_pairwise(self):
        pred = np.array([[0, 0, 10, 10], [5, 5, 15, 15]], dtype=np.float32)
        gt = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
        result = iou_matrix(pred, gt)
        assert result.shape == (2, 2)
        np.testing.assert_almost_equal(result[0, 0], 1.0)
        assert result[0, 1] == 0.0


class TestMatchImageStrict:
    """Test one-to-one greedy matching."""

    def test_perfect_match(self):
        boxes = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
        result = match_image_strict(boxes, boxes)
        assert result["tp"] == 2
        assert result["fp"] == 0
        assert result["fn"] == 0

    def test_no_predictions(self):
        gt = np.array([[0, 0, 10, 10]], dtype=np.float32)
        empty = np.zeros((0, 4), dtype=np.float32)
        result = match_image_strict(empty, gt)
        assert result["tp"] == 0
        assert result["fp"] == 0
        assert result["fn"] == 1

    def test_no_gt(self):
        pred = np.array([[0, 0, 10, 10]], dtype=np.float32)
        empty = np.zeros((0, 4), dtype=np.float32)
        result = match_image_strict(pred, empty)
        assert result["tp"] == 0
        assert result["fp"] == 1
        assert result["fn"] == 0

    def test_one_to_one_matching(self):
        """Two predictions overlap the same GT box. Only one should match."""
        pred = np.array([
            [0, 0, 10, 10],   # Perfect match with GT[0]
            [1, 1, 11, 11],   # Also overlaps GT[0] heavily
        ], dtype=np.float32)
        gt = np.array([[0, 0, 10, 10]], dtype=np.float32)
        scores = np.array([0.9, 0.8], dtype=np.float32)

        result = match_image_strict(pred, gt, scores)
        assert result["tp"] == 1
        assert result["fp"] == 1
        assert result["fn"] == 0

    def test_score_ordering(self):
        """Higher-score prediction gets priority in matching."""
        pred = np.array([
            [0, 0, 10, 10],   # Exact match
            [0, 0, 10, 10],   # Duplicate, lower score
        ], dtype=np.float32)
        gt = np.array([[0, 0, 10, 10]], dtype=np.float32)
        scores = np.array([0.5, 0.9], dtype=np.float32)

        result = match_image_strict(pred, gt, scores)
        # Score 0.9 matches first
        assert result["tp"] == 1
        assert result["fp"] == 1

    def test_iou_boundary(self):
        """IoU exactly 0.5 should count as TP."""
        pred = np.array([[0, 0, 10, 10]], dtype=np.float32)
        gt = np.array([[0, 0, 10, 20]], dtype=np.float32)
        result = match_image_strict(pred, gt)
        assert result["tp"] == 1
        assert result["fp"] == 0

    def test_iou_below_threshold(self):
        """IoU just below 0.5 should be FP."""
        pred = np.array([[0, 0, 10, 10]], dtype=np.float32)
        gt = np.array([[0, 0, 10, 21]], dtype=np.float32)
        # IoU = 100 / (100+210-100) = 100/210 ≈ 0.476 < 0.5
        result = match_image_strict(pred, gt)
        assert result["tp"] == 0
        assert result["fp"] == 1
        assert result["fn"] == 1


class TestGlobalEvaluation:
    """Test global F1 aggregation across images."""

    def test_global_aggregation(self):
        """TP/FP/FN should be summed globally, not averaged per image."""
        pred_by_key = {
            "img1": (np.array([[0, 0, 10, 10]], dtype=np.float32),
                     np.array([0.9], dtype=np.float32)),
            "img2": (np.array([[0, 0, 10, 10]], dtype=np.float32),
                     np.array([0.9], dtype=np.float32)),
        }
        gt_by_key = {
            "img1": np.array([[0, 0, 10, 10]], dtype=np.float32),
            "img2": np.array([
                [0, 0, 10, 10],
                [20, 20, 30, 30],
            ], dtype=np.float32),
        }
        result = evaluate_global(pred_by_key, gt_by_key)
        assert result.tp == 2
        assert result.fp == 0
        assert result.fn == 1  # Missed GT box in img2
        # Precision = 2/2 = 1.0, Recall = 2/3 = 0.667
        np.testing.assert_almost_equal(result.precision, 1.0)
        np.testing.assert_almost_equal(result.recall, 2.0 / 3.0, decimal=5)

    def test_empty_predictions(self):
        gt_by_key = {
            "img1": np.array([[0, 0, 10, 10]], dtype=np.float32),
        }
        result = evaluate_global({}, gt_by_key)
        assert result.tp == 0
        assert result.fn == 1
        assert result.f1 == 0.0

    def test_per_image_results(self):
        pred_by_key = {
            "img1": (np.array([[0, 0, 10, 10]], dtype=np.float32),
                     np.array([0.9], dtype=np.float32)),
        }
        gt_by_key = {
            "img1": np.array([[0, 0, 10, 10]], dtype=np.float32),
        }
        result = evaluate_global(pred_by_key, gt_by_key)
        assert len(result.image_results) == 1
        ir = result.image_results[0]
        assert ir.pair_key == "img1"
        assert ir.tp == 1
        assert ir.f1 == 1.0

    def test_threshold_filtering(self):
        pred_by_key = {
            "img1": (
                np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32),
                np.array([0.9, 0.1], dtype=np.float32),
            ),
        }
        gt_by_key = {
            "img1": np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32),
        }
        # With threshold 0.5, only the first prediction survives
        result = evaluate_global(pred_by_key, gt_by_key, score_threshold=0.5)
        assert result.tp == 1
        assert result.fn == 1

    def test_reproduces_archived_result(self):
        """Verify the evaluator's math matches the archived fold-0 result."""
        # Archived: TP=238, FP=20, FN=30
        result = GlobalResult(tp=238, fp=20, fn=30)
        np.testing.assert_almost_equal(result.precision, 238 / 258, decimal=5)
        np.testing.assert_almost_equal(result.recall, 238 / 268, decimal=5)
        expected_f1 = 2 * (238 / 258) * (238 / 268) / ((238 / 258) + (238 / 268))
        np.testing.assert_almost_equal(result.f1, expected_f1, decimal=5)
        np.testing.assert_almost_equal(result.f1, 0.9049, decimal=3)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
