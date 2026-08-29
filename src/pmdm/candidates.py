"""Common candidate type and utilities — Integration Plan Phase 3.

A Candidate is the universal unit exchanged between all detection branches
(neural, classical) and downstream stages (scorer, submission writer).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class Candidate:
    """A single detection candidate in template-image pixel space."""
    pair_id: str                        # e.g. "train_042" or "test_017"
    box: tuple[int, int, int, int]      # (left_x, top_y, right_x, bottom_y)
    confidence: float
    source: str                         # e.g. "task1_neural", "classical", "fusion"
    diagnostics: dict = field(default_factory=dict)

    @property
    def left_x(self) -> int:
        return self.box[0]

    @property
    def top_y(self) -> int:
        return self.box[1]

    @property
    def right_x(self) -> int:
        return self.box[2]

    @property
    def bottom_y(self) -> int:
        return self.box[3]

    @property
    def width(self) -> int:
        return self.box[2] - self.box[0]

    @property
    def height(self) -> int:
        return self.box[3] - self.box[1]

    @property
    def area(self) -> int:
        return self.width * self.height

    def as_array(self) -> np.ndarray:
        return np.array(self.box, dtype=np.float32)

    def is_valid(self) -> bool:
        return (
            self.left_x < self.right_x
            and self.top_y < self.bottom_y
            and self.left_x >= 0
            and self.top_y >= 0
            and 0 <= self.confidence <= 1.0
        )


def candidates_from_arrays(
    pair_id: str,
    boxes: np.ndarray,
    scores: np.ndarray,
    source: str = "task1_neural",
) -> list[Candidate]:
    """Convert (N,4) boxes + (N,) scores into a list of Candidates."""
    out = []
    for i in range(len(boxes)):
        box = tuple(int(round(float(x))) for x in boxes[i])
        out.append(Candidate(
            pair_id=pair_id,
            box=box,
            confidence=float(scores[i]),
            source=source,
        ))
    return out


def candidates_to_arrays(
    candidates: list[Candidate],
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a list of Candidates back to (boxes, scores) arrays."""
    if not candidates:
        return np.zeros((0, 4), dtype=np.float32), np.zeros(0, dtype=np.float32)
    boxes = np.array([c.box for c in candidates], dtype=np.float32)
    scores = np.array([c.confidence for c in candidates], dtype=np.float32)
    return boxes, scores


def merge_candidates(
    *candidate_lists: list[Candidate],
    iou_threshold: float = 0.5,
) -> list[Candidate]:
    """Conservative merge: for overlapping candidates from different sources,
    keep the one with highest confidence. Preserves non-overlapping ones from all sources."""
    from .metric import iou_matrix

    all_cands = []
    for cl in candidate_lists:
        all_cands.extend(cl)

    if not all_cands:
        return []

    # Group by pair_id
    by_pair: dict[str, list[Candidate]] = {}
    for c in all_cands:
        by_pair.setdefault(c.pair_id, []).append(c)

    merged = []
    for pair_id, cands in by_pair.items():
        # Sort by confidence descending
        cands = sorted(cands, key=lambda c: -c.confidence)
        boxes = np.array([c.box for c in cands], dtype=np.float32)
        keep = np.ones(len(cands), dtype=bool)

        for i in range(len(cands)):
            if not keep[i]:
                continue
            for j in range(i + 1, len(cands)):
                if not keep[j]:
                    continue
                iou = iou_matrix(boxes[i:i+1], boxes[j:j+1])[0, 0]
                if iou >= iou_threshold:
                    # Keep higher-confidence one (i is already higher)
                    keep[j] = False
                    # Record the merge in diagnostics
                    cands[i].diagnostics["merged_with"] = cands[i].diagnostics.get(
                        "merged_with", []
                    ) + [cands[j].source]

        merged.extend(c for c, k in zip(cands, keep) if k)

    return merged


def filter_candidates(
    candidates: list[Candidate],
    min_confidence: Optional[float] = None,
    max_per_image: Optional[int] = None,
    valid_only: bool = True,
) -> list[Candidate]:
    """Filter candidates by confidence, validity, and count per image."""
    out = candidates

    if valid_only:
        out = [c for c in out if c.is_valid()]

    if min_confidence is not None:
        out = [c for c in out if c.confidence >= min_confidence]

    if max_per_image is not None:
        by_pair: dict[str, list[Candidate]] = {}
        for c in out:
            by_pair.setdefault(c.pair_id, []).append(c)
        result = []
        for pair_id, cands in by_pair.items():
            cands = sorted(cands, key=lambda c: -c.confidence)
            result.extend(cands[:max_per_image])
        out = result

    return out
