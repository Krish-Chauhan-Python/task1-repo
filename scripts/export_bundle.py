"""Export the trained checkpoint as a verified bundle — Phase 4.

Usage:
    set PMDM_DATA=c:\\AltairProjects\\TestingCyberAI\\Task1\\PackagingMaterialDifferenceMiningDataset
    python scripts/export_bundle.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pmdm.packaging import export_bundle, verify_bundle  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def main():
    checkpoint = REPO / "checkpoints" / "stage1_fold0_convnext_tiny" / "best.pt"
    output_dir = REPO / "bundle" / "task1_convnext_tiny_fold0"

    if not checkpoint.exists():
        print(f"ERROR: Checkpoint not found: {checkpoint}")
        sys.exit(1)

    print(f"Exporting bundle from: {checkpoint}")
    print(f"Output: {output_dir}")

    export_bundle(
        checkpoint_path=checkpoint,
        output_dir=output_dir,
        backbone="convnext_tiny",
    )

    print("\nVerifying bundle...")
    valid, errors = verify_bundle(output_dir)
    if valid:
        print("[OK] Bundle verification PASSED")
    else:
        print("[FAIL] Bundle verification FAILED:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)

    # List bundle contents
    print("\nBundle contents:")
    for p in sorted(output_dir.rglob("*")):
        if p.is_file():
            size = p.stat().st_size
            rel = p.relative_to(output_dir)
            if size > 1024 * 1024:
                print(f"  {rel} ({size / 1024 / 1024:.1f} MB)")
            elif size > 1024:
                print(f"  {rel} ({size / 1024:.1f} KB)")
            else:
                print(f"  {rel} ({size} B)")


if __name__ == "__main__":
    main()
