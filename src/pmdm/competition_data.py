"""Competition dataset validation and metadata — Integration Plan Phase 2.

Provides:
  - Pair-level validation: existence, dimension matching, coordinate sanity.
  - Box-level validation: bounds, orientation, duplicates.
  - Deterministic dataset profile generation.
  - Fold assignment recording.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd

from .config import (
    CSV_HEADER,
    DATA,
    N_FOLDS,
    N_TEST,
    N_TRAIN,
    TRAIN_CSV,
    pair_names,
)
from .folds import split as fold_split


# ---------------------------------------------------------------------------
# Validation result types
# ---------------------------------------------------------------------------

@dataclass
class PairInfo:
    """Metadata for a single image pair."""
    split: str
    idx: int
    template_name: str
    photo_name: str
    template_exists: bool = False
    photo_exists: bool = False
    template_shape: Optional[tuple[int, int, int]] = None
    photo_shape: Optional[tuple[int, int, int]] = None
    dimensions_match: bool = False
    n_boxes: int = 0
    errors: list[str] = field(default_factory=list)


@dataclass
class BoxInfo:
    """Validation result for a single box."""
    pair_idx: int
    left_x: int
    top_y: int
    right_x: int
    bottom_y: int
    width: int = 0
    height: int = 0
    area: int = 0
    errors: list[str] = field(default_factory=list)


@dataclass
class DatasetProfile:
    """Deterministic dataset profile for reproducibility."""
    n_train_pairs: int = 0
    n_test_pairs: int = 0
    n_total_boxes: int = 0
    n_valid_pairs: int = 0
    n_invalid_pairs: int = 0
    n_valid_boxes: int = 0
    n_invalid_boxes: int = 0
    unique_sizes: list[str] = field(default_factory=list)
    box_size_stats: dict = field(default_factory=dict)
    pair_errors: list[dict] = field(default_factory=list)
    box_errors: list[dict] = field(default_factory=list)
    fold_assignments: dict[str, list[int]] = field(default_factory=dict)
    csv_checksum: str = ""


# ---------------------------------------------------------------------------
# Core validation functions
# ---------------------------------------------------------------------------

def validate_pair(split: str, idx: int, data_root: Optional[Path] = None) -> PairInfo:
    """Validate a single image pair."""
    root = data_root or DATA
    t_name, p_name = pair_names(split, idx)
    sub = root / split

    info = PairInfo(
        split=split,
        idx=idx,
        template_name=t_name,
        photo_name=p_name,
    )

    t_path = sub / t_name
    p_path = sub / p_name

    # Check existence
    info.template_exists = t_path.exists()
    info.photo_exists = p_path.exists()

    if not info.template_exists:
        info.errors.append(f"Template not found: {t_path}")
    if not info.photo_exists:
        info.errors.append(f"Photo not found: {p_path}")

    if not (info.template_exists and info.photo_exists):
        return info

    # Read and check dimensions
    t = cv2.imread(str(t_path))
    p = cv2.imread(str(p_path))

    if t is None:
        info.errors.append(f"Cannot read template: {t_path}")
        return info
    if p is None:
        info.errors.append(f"Cannot read photo: {p_path}")
        return info

    info.template_shape = tuple(t.shape)
    info.photo_shape = tuple(p.shape)
    info.dimensions_match = t.shape[:2] == p.shape[:2]

    if not info.dimensions_match:
        info.errors.append(
            f"Dimension mismatch: template {t.shape[:2]} vs photo {p.shape[:2]}"
        )

    return info


def validate_boxes(
    df: pd.DataFrame,
    pair_shapes: Optional[dict[int, tuple[int, int]]] = None,
) -> tuple[list[BoxInfo], list[str]]:
    """Validate all boxes in a train.csv dataframe.

    Returns (box_infos, global_errors).
    """
    box_infos = []
    global_errors = []

    # Check required columns
    for col in CSV_HEADER:
        if col not in df.columns:
            global_errors.append(f"Missing column: {col}")

    if global_errors:
        return box_infos, global_errors

    # Check for duplicates
    coord_cols = ["template_image", "left_x", "top_y", "right_x", "bottom_y"]
    dupes = df.duplicated(subset=coord_cols, keep=False)
    if dupes.any():
        global_errors.append(f"Duplicate boxes: {int(dupes.sum())} rows")

    for r in df.itertuples(index=False):
        idx = int(str(r.template_image).split("_")[-1].split(".")[0])
        bi = BoxInfo(
            pair_idx=idx,
            left_x=int(r.left_x),
            top_y=int(r.top_y),
            right_x=int(r.right_x),
            bottom_y=int(r.bottom_y),
        )
        bi.width = bi.right_x - bi.left_x
        bi.height = bi.bottom_y - bi.top_y
        bi.area = bi.width * bi.height

        # Inverted coordinates
        if bi.left_x >= bi.right_x:
            bi.errors.append(f"Inverted x: left_x={bi.left_x} >= right_x={bi.right_x}")
        if bi.top_y >= bi.bottom_y:
            bi.errors.append(f"Inverted y: top_y={bi.top_y} >= bottom_y={bi.bottom_y}")

        # Negative coordinates
        if bi.left_x < 0 or bi.top_y < 0:
            bi.errors.append(f"Negative coordinates: ({bi.left_x}, {bi.top_y})")

        # Out of bounds
        if pair_shapes and idx in pair_shapes:
            h, w = pair_shapes[idx]
            if bi.right_x > w or bi.bottom_y > h:
                bi.errors.append(
                    f"Out of bounds: box ({bi.right_x},{bi.bottom_y}) > image ({w},{h})"
                )

        # Zero-area
        if bi.width <= 0 or bi.height <= 0:
            bi.errors.append(f"Zero or negative area: {bi.width}x{bi.height}")

        box_infos.append(bi)

    return box_infos, global_errors


def build_dataset_profile(
    data_root: Optional[Path] = None,
    validate_images: bool = True,
) -> DatasetProfile:
    """Build a complete, deterministic dataset profile.

    Parameters
    ----------
    data_root : path to dataset root (contains train/, test/)
    validate_images : if True, actually read images to verify shapes

    Returns
    -------
    DatasetProfile
    """
    root = data_root or DATA
    profile = DatasetProfile()

    # CSV checksum
    csv_path = root / "train" / "train.csv"
    if csv_path.exists():
        profile.csv_checksum = hashlib.sha256(csv_path.read_bytes()).hexdigest()

    # Validate train pairs
    pair_shapes: dict[int, tuple[int, int]] = {}
    train_errors = []
    for idx in range(N_TRAIN):
        if validate_images:
            pi = validate_pair("train", idx, root)
            if pi.errors:
                train_errors.append({"pair": f"train_{idx:03d}", "errors": pi.errors})
            if pi.template_shape:
                pair_shapes[idx] = (pi.template_shape[0], pi.template_shape[1])
        profile.n_train_pairs += 1

    # Validate test pairs
    test_errors = []
    for idx in range(N_TEST):
        if validate_images:
            pi = validate_pair("test", idx, root)
            if pi.errors:
                test_errors.append({"pair": f"test_{idx:03d}", "errors": pi.errors})
        profile.n_test_pairs += 1

    profile.pair_errors = train_errors + test_errors
    profile.n_valid_pairs = (N_TRAIN + N_TEST) - len(profile.pair_errors)
    profile.n_invalid_pairs = len(profile.pair_errors)

    # Validate boxes
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        profile.n_total_boxes = len(df)
        box_infos, box_global_errors = validate_boxes(df, pair_shapes)

        invalid_boxes = [bi for bi in box_infos if bi.errors]
        profile.n_valid_boxes = len(box_infos) - len(invalid_boxes)
        profile.n_invalid_boxes = len(invalid_boxes)
        profile.box_errors = [
            {"pair": bi.pair_idx, "box": (bi.left_x, bi.top_y, bi.right_x, bi.bottom_y),
             "errors": bi.errors}
            for bi in invalid_boxes
        ]

        # Box size stats
        widths = [bi.width for bi in box_infos if bi.width > 0]
        heights = [bi.height for bi in box_infos if bi.height > 0]
        if widths:
            profile.box_size_stats = {
                "median_width": float(np.median(widths)),
                "median_height": float(np.median(heights)),
                "min_width": int(min(widths)),
                "max_width": int(max(widths)),
                "min_height": int(min(heights)),
                "max_height": int(max(heights)),
                "under_16px": int(sum(1 for w, h in zip(widths, heights) if w < 16 and h < 16)),
                "exactly_8x8": int(sum(1 for w, h in zip(widths, heights) if w == 8 and h == 8)),
            }

    # Unique image sizes
    if pair_shapes:
        sizes = sorted(set(f"{w}x{h}" for h, w in pair_shapes.values()))
        profile.unique_sizes = sizes

    # Fold assignments
    for fold in range(N_FOLDS):
        train_idx, val_idx = fold_split(fold)
        profile.fold_assignments[f"fold_{fold}"] = {
            "train": train_idx, "val": val_idx
        }

    return profile


def save_profile(profile: DatasetProfile, path: Path) -> None:
    """Save dataset profile as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = asdict(profile)
    path.write_text(json.dumps(data, indent=2, default=str))


def validate_dataset(
    data_root: Optional[Path] = None,
    validate_images: bool = True,
    strict: bool = True,
) -> DatasetProfile:
    """Full dataset validation, optionally raising on errors.

    Parameters
    ----------
    data_root : dataset root
    validate_images : read images to check shapes
    strict : if True, raise ValueError on any error
    """
    profile = build_dataset_profile(data_root, validate_images)

    if strict:
        if profile.pair_errors:
            msg = "\n".join(
                f"  {e['pair']}: {e['errors']}" for e in profile.pair_errors
            )
            raise ValueError(f"Dataset validation failed:\n{msg}")
        if profile.box_errors:
            msg = "\n".join(
                f"  pair {e['pair']}: box {e['box']} — {e['errors']}"
                for e in profile.box_errors
            )
            raise ValueError(f"Box validation failed:\n{msg}")

    return profile
