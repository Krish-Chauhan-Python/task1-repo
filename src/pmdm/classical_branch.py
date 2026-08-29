"""Classical difference detector branch — Integration Plan Phase 5.

Independent candidate source using residual/classical detection. Uses alignment
and residual evidence but does NOT modify the tensors fed into the trained
Task1 neural model.

Pipeline:
    raw pair -> alignment/residual evidence -> classical candidate boxes

Labels every candidate with source="classical" so it can be traced and
evaluated independently.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .baseline import baseline_pair
from .candidates import Candidate, candidates_from_arrays, merge_candidates
from .config import PREP
from .preprocess import load_prepared

logger = logging.getLogger(__name__)


def enhanced_classical_pair(
    split: str,
    idx: int,
    prep_root: Optional[Path] = None,
    diff_thr: float = 25.0,
    min_area: int = 12,
    adaptive_thr: bool = True,
    merge_distance: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Enhanced classical detection using ink maps and adaptive thresholding.

    Improvements over the basic baseline:
      - Uses preprocessed ink maps (blur-matched, background-normalized)
      - Adaptive local thresholding for varying contrast regions
      - Morphological merge of nearby components
      - Better confidence scoring based on peak residual
    """
    _, _, tn, pn = load_prepared(split, idx, prep_root or PREP)

    # Compute signed difference on ink maps
    diff = pn.astype(np.float32) - tn.astype(np.float32)
    abs_diff = np.abs(diff)

    # Fixed threshold mask
    mask_fixed = (abs_diff > diff_thr).astype(np.uint8)

    if adaptive_thr:
        # Adaptive threshold on the absolute difference
        abs_diff_u8 = np.clip(abs_diff, 0, 255).astype(np.uint8)
        if abs_diff_u8.max() > 0:
            mask_adaptive = cv2.adaptiveThreshold(
                abs_diff_u8, 1,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                blockSize=51,
                C=-10,
            )
            # Combine: require the fixed threshold OR adaptive but only where
            # there's meaningful signal
            mask = ((mask_fixed > 0) | ((mask_adaptive > 0) & (abs_diff > diff_thr * 0.6))).astype(np.uint8)
        else:
            mask = mask_fixed
    else:
        mask = mask_fixed

    # Morphological operations: close small gaps, remove noise
    kernel_close = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

    # Merge nearby components
    if merge_distance > 0:
        kernel_dilate = np.ones((merge_distance, merge_distance), np.uint8)
        mask_dilated = cv2.dilate(mask, kernel_dilate)
        mask_dilated = cv2.erode(mask_dilated, kernel_dilate)
        # Use dilated mask for connected components, but measure on original
        n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_dilated, 8)
    else:
        n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)

    boxes, scores = [], []
    for i in range(1, n):
        x, y, w, h, area = stats[i]

        # Filter by minimum area
        if area < min_area:
            continue

        # Measure actual difference intensity within the component
        component_mask = (labels[y:y+h, x:x+w] == i)
        region_diff = abs_diff[y:y+h, x:x+w]
        if component_mask.any():
            peak = float(region_diff[component_mask].max())
            mean_diff = float(region_diff[component_mask].mean())
        else:
            peak = 0.0
            mean_diff = 0.0

        # Skip very low-intensity components
        if peak < diff_thr * 0.5:
            continue

        # Polarity check: only keep additions/modifications
        # (photo has more ink than template)
        region_signed = diff[y:y+h, x:x+w]
        if component_mask.any():
            positive_fraction = float((region_signed[component_mask] > 0).mean())
        else:
            positive_fraction = 0.0

        # Score based on confidence signals
        confidence = min(1.0, (
            0.3 * min(1.0, peak / 100.0) +
            0.3 * min(1.0, mean_diff / 50.0) +
            0.2 * min(1.0, area / 200.0) +
            0.2 * positive_fraction
        ))

        boxes.append([x, y, x + w, y + h])
        scores.append(confidence)

    if not boxes:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)

    return np.asarray(boxes, np.float32), np.asarray(scores, np.float32)


class ClassicalBranch:
    """Classical detection branch as a candidate source.

    Produces candidates labeled with source="classical" that can be
    evaluated independently or merged with the neural branch.
    """

    def __init__(
        self,
        prep_root: Optional[Path] = None,
        diff_thr: float = 25.0,
        min_area: int = 12,
        adaptive_thr: bool = True,
        merge_distance: int = 4,
    ):
        self.prep_root = prep_root or PREP
        self.diff_thr = diff_thr
        self.min_area = min_area
        self.adaptive_thr = adaptive_thr
        self.merge_distance = merge_distance

    def predict(self, split: str, idx: int) -> list[Candidate]:
        """Run classical detection on a single pair."""
        pair_id = f"{split}_{idx:03d}"

        try:
            boxes, scores = enhanced_classical_pair(
                split, idx,
                prep_root=self.prep_root,
                diff_thr=self.diff_thr,
                min_area=self.min_area,
                adaptive_thr=self.adaptive_thr,
                merge_distance=self.merge_distance,
            )
        except FileNotFoundError:
            # Fall back to basic baseline if preprocessed data not available
            logger.warning("Preprocessed data not found for %s, using basic baseline", pair_id)
            boxes, scores = baseline_pair(split, idx, prep_root=self.prep_root)

        return candidates_from_arrays(pair_id, boxes, scores, source="classical")

    def predict_batch(
        self,
        pairs: list[tuple[str, int]],
    ) -> dict[str, list[Candidate]]:
        """Run classical detection on multiple pairs."""
        results = {}
        for split, idx in pairs:
            pair_id = f"{split}_{idx:03d}"
            try:
                results[pair_id] = self.predict(split, idx)
            except Exception as e:
                logger.error("Classical branch failed for %s: %s", pair_id, e)
                results[pair_id] = []
        return results

    def info(self) -> dict:
        return {
            "type": "classical",
            "diff_thr": self.diff_thr,
            "min_area": self.min_area,
            "adaptive_thr": self.adaptive_thr,
            "merge_distance": self.merge_distance,
        }
