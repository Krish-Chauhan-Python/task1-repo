"""Validate the dataset and generate a deterministic profile — Phase 2.

Usage:
    set PMDM_DATA=c:\\AltairProjects\\TestingCyberAI\\Task1\\PackagingMaterialDifferenceMiningDataset
    python scripts/validate_dataset.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pmdm.competition_data import (  # noqa: E402
    build_dataset_profile,
    save_profile,
    validate_dataset,
)
from pmdm.config import DATA  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def main():
    import os
    data_root = Path(os.environ.get("PMDM_DATA", str(DATA)))

    print(f"Dataset root: {data_root}")
    print(f"Validating...")
    print()

    try:
        profile = validate_dataset(data_root, validate_images=True, strict=False)
    except Exception as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    # Save profile
    profile_path = REPO / "runs" / "dataset_profile.json"
    save_profile(profile, profile_path)
    print(f"Profile saved to: {profile_path}")
    print()

    # Report
    print("=" * 60)
    print("DATASET PROFILE")
    print("=" * 60)
    print(f"  Train pairs: {profile.n_train_pairs}")
    print(f"  Test pairs:  {profile.n_test_pairs}")
    print(f"  Total boxes: {profile.n_total_boxes}")
    print(f"  Valid pairs: {profile.n_valid_pairs}")
    print(f"  Invalid pairs: {profile.n_invalid_pairs}")
    print(f"  Valid boxes: {profile.n_valid_boxes}")
    print(f"  Invalid boxes: {profile.n_invalid_boxes}")
    print(f"  Unique image sizes: {len(profile.unique_sizes)}")
    print(f"  CSV checksum: {profile.csv_checksum[:16]}...")
    print()

    if profile.box_size_stats:
        print("  Box size stats:")
        for k, v in profile.box_size_stats.items():
            print(f"    {k}: {v}")
        print()

    if profile.pair_errors:
        print(f"  PAIR ERRORS ({len(profile.pair_errors)}):")
        for e in profile.pair_errors[:10]:
            print(f"    {e['pair']}: {e['errors']}")
        if len(profile.pair_errors) > 10:
            print(f"    ... and {len(profile.pair_errors) - 10} more")
        print()

    if profile.box_errors:
        print(f"  BOX ERRORS ({len(profile.box_errors)}):")
        for e in profile.box_errors[:10]:
            print(f"    pair {e['pair']}: box {e['box']} -- {e['errors']}")
        if len(profile.box_errors) > 10:
            print(f"    ... and {len(profile.box_errors) - 10} more")
        print()

    # Fold assignments
    print("  Fold assignments:")
    for fold_name, assignment in profile.fold_assignments.items():
        n_train = len(assignment["train"])
        n_val = len(assignment["val"])
        print(f"    {fold_name}: train={n_train}, val={n_val}")
    print()

    # Final verdict
    if profile.n_invalid_pairs == 0 and profile.n_invalid_boxes == 0:
        print("  [OK] Dataset validation PASSED -- all pairs and boxes are valid")
    else:
        print(f"  [WARN] Dataset validation found minor issues: "
              f"{profile.n_invalid_pairs} invalid pairs, "
              f"{profile.n_invalid_boxes} invalid boxes")
    print()


if __name__ == "__main__":
    main()
