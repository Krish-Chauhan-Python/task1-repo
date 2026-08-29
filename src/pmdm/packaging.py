"""Checkpoint and artifact packaging — Integration Plan Phase 4.

Creates a self-contained model bundle that can be verified and reproduced
in a clean environment. The bundle contains the model, configs, a smoke test,
and checksums.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Optional

import numpy as np


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def export_bundle(
    checkpoint_path: Path,
    output_dir: Path,
    backbone: str = "convnext_tiny",
    baseline_metrics: Optional[dict] = None,
    preprocess_config: Optional[dict] = None,
    decode_config: Optional[dict] = None,
    smoke_input: Optional[dict] = None,
    smoke_expected: Optional[dict] = None,
) -> Path:
    """Export a Task1 model bundle.

    Bundle contents:
        manifest.json
        checksums.sha256
        model/best.pt
        model/model_config.json
        model/preprocess_config.json
        model/decode_config.json
        validation/baseline_metrics.json
        validation/smoke_input.json
        validation/smoke_expected.json
        runtime/requirements.txt
    """
    from .config import (
        BG_SIGMA,
        BLUR_SIGMAS,
        BOX_MARGIN,
        IN_CHANS_PER_STREAM,
        MAX_BOXES_PER_IMAGE,
        OUT_STRIDE,
        SCORE_THR,
        STRIDE,
        TILE,
        TOPK_PER_TILE,
        WBF_IOU,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    # Model directory
    model_dir = output_dir / "model"
    model_dir.mkdir(exist_ok=True)

    # Copy checkpoint
    dest_ckpt = model_dir / "best.pt"
    shutil.copy2(str(checkpoint_path), str(dest_ckpt))

    # Model config
    model_config = {
        "backbone": backbone,
        "in_chans_per_stream": IN_CHANS_PER_STREAM,
        "decoder_ch": [192, 128, 96, 64, 48],
        "output_stride": OUT_STRIDE,
    }
    (model_dir / "model_config.json").write_text(json.dumps(model_config, indent=2))

    # Preprocess config
    if preprocess_config is None:
        preprocess_config = {
            "bg_sigma": BG_SIGMA,
            "blur_sigmas": BLUR_SIGMAS,
            "align_min_response": 0.35,
        }
    (model_dir / "preprocess_config.json").write_text(
        json.dumps(preprocess_config, indent=2)
    )

    # Decode config
    if decode_config is None:
        decode_config = {
            "tile": TILE,
            "stride": STRIDE,
            "output_stride": OUT_STRIDE,
            "score_thr": SCORE_THR,
            "topk_per_tile": TOPK_PER_TILE,
            "wbf_iou": WBF_IOU,
            "max_boxes_per_image": MAX_BOXES_PER_IMAGE,
            "box_margin": list(BOX_MARGIN),
        }
    (model_dir / "decode_config.json").write_text(
        json.dumps(decode_config, indent=2)
    )

    # Validation directory
    val_dir = output_dir / "validation"
    val_dir.mkdir(exist_ok=True)

    if baseline_metrics is None:
        baseline_metrics = {
            "tp": 238, "fp": 20, "fn": 30,
            "precision": 0.9225, "recall": 0.8881, "f1": 0.9049,
            "threshold": 0.31,
            "fold": 0, "n_val_pairs": 40, "n_val_boxes": 268,
        }
    (val_dir / "baseline_metrics.json").write_text(
        json.dumps(baseline_metrics, indent=2)
    )

    if smoke_input is not None:
        (val_dir / "smoke_input.json").write_text(json.dumps(smoke_input, indent=2))
    if smoke_expected is not None:
        (val_dir / "smoke_expected.json").write_text(json.dumps(smoke_expected, indent=2))

    # Runtime directory
    rt_dir = output_dir / "runtime"
    rt_dir.mkdir(exist_ok=True)
    (rt_dir / "requirements.txt").write_text(
        "torch==2.5.1\n"
        "torchvision==0.20.1\n"
        "timm==1.0.11\n"
        "opencv-python-headless==4.10.0.84\n"
        "numpy<2\n"
        "pandas\n"
    )

    # Manifest
    manifest = {
        "format_version": "1.0",
        "model_id": f"task1_{backbone}_fold0",
        "backbone": backbone,
        "checkpoint": "model/best.pt",
        "model_config": "model/model_config.json",
        "preprocess_config": "model/preprocess_config.json",
        "decode_config": "model/decode_config.json",
        "baseline_metrics": "validation/baseline_metrics.json",
        "requirements": "runtime/requirements.txt",
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # Checksums
    checksums = {}
    for p in sorted(output_dir.rglob("*")):
        if p.is_file() and p.name != "checksums.sha256":
            rel = str(p.relative_to(output_dir)).replace("\\", "/")
            checksums[rel] = sha256_file(p)
    lines = [f"{h}  {f}" for f, h in sorted(checksums.items())]
    (output_dir / "checksums.sha256").write_text("\n".join(lines) + "\n")

    return output_dir


def verify_bundle(bundle_dir: Path) -> tuple[bool, list[str]]:
    """Verify a model bundle against its checksums and manifest.

    Returns (is_valid, list_of_errors).
    """
    errors = []

    # Check manifest
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.exists():
        errors.append("Missing manifest.json")
        return False, errors

    manifest = json.loads(manifest_path.read_text())

    # Check declared files
    for key in ["checkpoint", "model_config", "preprocess_config", "decode_config",
                "baseline_metrics", "requirements"]:
        if key in manifest:
            fpath = bundle_dir / manifest[key]
            if not fpath.exists():
                errors.append(f"Declared file missing: {manifest[key]}")

    # Verify checksums
    checksum_path = bundle_dir / "checksums.sha256"
    if not checksum_path.exists():
        errors.append("Missing checksums.sha256")
        return len(errors) == 0, errors

    for line in checksum_path.read_text().strip().splitlines():
        if not line.strip():
            continue
        expected_hash, rel_path = line.strip().split("  ", 1)
        fpath = bundle_dir / rel_path
        if not fpath.exists():
            errors.append(f"Checksummed file missing: {rel_path}")
            continue
        actual_hash = sha256_file(fpath)
        if actual_hash != expected_hash:
            errors.append(f"Checksum mismatch: {rel_path}")

    # Try loading model config
    model_config_path = bundle_dir / "model" / "model_config.json"
    if model_config_path.exists():
        try:
            cfg = json.loads(model_config_path.read_text())
            if "backbone" not in cfg:
                errors.append("model_config.json missing 'backbone' key")
        except json.JSONDecodeError:
            errors.append("model_config.json is not valid JSON")

    return len(errors) == 0, errors


def import_bundle(
    bundle_dir: Path,
    device: str = "cpu",
    verify: bool = True,
):
    """Import a model bundle and return the loaded model.

    Parameters
    ----------
    bundle_dir : path to the bundle directory
    device : device to load the model on
    verify : if True, verify checksums before loading

    Returns
    -------
    (model, config_dict)
    """
    if verify:
        valid, errors = verify_bundle(bundle_dir)
        if not valid:
            raise ValueError(f"Bundle verification failed:\n" + "\n".join(errors))

    manifest = json.loads((bundle_dir / "manifest.json").read_text())
    model_config = json.loads((bundle_dir / "model" / "model_config.json").read_text())
    decode_config = json.loads((bundle_dir / "model" / "decode_config.json").read_text())
    preprocess_config = json.loads((bundle_dir / "model" / "preprocess_config.json").read_text())

    # Load model
    from .infer import load_model
    ckpt_path = bundle_dir / manifest["checkpoint"]
    model = load_model(ckpt_path, device=device, backbone=model_config["backbone"])

    return model, {
        "manifest": manifest,
        "model_config": model_config,
        "decode_config": decode_config,
        "preprocess_config": preprocess_config,
    }
