"""Strict submission schema validation and writing — Integration Plan Phase 1.

Ensures:
  - Exactly the required six columns.
  - All coordinates are integers, non-negative, non-inverted.
  - No duplicate boxes.
  - All 100 test pairs are represented (even if with zero predictions).
  - Deterministic row ordering.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import CSV_HEADER, N_TEST, pair_names

REQUIRED_COLUMNS = CSV_HEADER  # template_image, photo_image, left_x, top_y, right_x, bottom_y


def validate_and_write(
    candidates: dict[str, tuple[np.ndarray, np.ndarray]],
    threshold: float,
    out_path: str | Path,
    n_test: int = N_TEST,
    require_all_pairs: bool = True,
) -> pd.DataFrame:
    """Write a competition-valid submission CSV.

    Parameters
    ----------
    candidates : dict mapping template_name -> (boxes (N,4), scores (N,))
    threshold : score threshold below which predictions are dropped
    out_path : where to write the CSV
    n_test : expected number of test pairs
    require_all_pairs : if True, all test pairs must appear

    Returns
    -------
    The submission DataFrame
    """
    rows = []
    seen_pairs = set()

    for template_name in sorted(candidates.keys()):
        boxes, scores = candidates[template_name]
        photo_name = template_name.replace("template/", "photo/").replace(
            "_template_", "_photo_"
        )
        seen_pairs.add(template_name)
        for (x1, y1, x2, y2), s in zip(boxes, scores):
            if s < threshold:
                continue
            # Force integer coordinates
            ix1, iy1 = int(round(x1)), int(round(y1))
            ix2, iy2 = int(round(x2)), int(round(y2))
            # Skip invalid
            if ix1 >= ix2 or iy1 >= iy2:
                continue
            if ix1 < 0 or iy1 < 0:
                continue
            rows.append([template_name, photo_name, ix1, iy1, ix2, iy2])

    df = pd.DataFrame(rows, columns=REQUIRED_COLUMNS)

    # Check for duplicates
    dupes = df.duplicated(subset=REQUIRED_COLUMNS, keep="first")
    if dupes.any():
        df = df[~dupes].reset_index(drop=True)

    # Validate all test pairs present
    if require_all_pairs:
        for i in range(n_test):
            t_name, _ = pair_names("test", i)
            if t_name not in seen_pairs:
                raise ValueError(f"Missing test pair: {t_name}")

    # Deterministic sort
    df = df.sort_values(by=REQUIRED_COLUMNS).reset_index(drop=True)

    df.to_csv(out_path, index=False)
    return df
