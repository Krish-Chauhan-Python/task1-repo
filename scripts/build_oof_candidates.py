"""Generate one leakage-safe neural OOF artifact from a finished fold checkpoint."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from pmdm.config import CKPT, PREP
from pmdm.dataset import load_gt
from pmdm.folds import split as fold_split
from pmdm.infer import load_model, predict_pair
from pmdm.metric import match_image, sweep_threshold
from pmdm.oof import sha256_file, write_manifest


def format_seconds(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def format_bytes(value: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f}{unit}"
        value /= 1024
    return f"{value:.1f}GB"


def gpu_memory(device: str) -> str:
    if "cuda" not in device:
        return "cpu"
    try:
        import torch
        if not torch.cuda.is_available():
            return "cuda-unavailable"
        return (f"gpu_alloc={format_bytes(torch.cuda.memory_allocated())} "
                f"gpu_reserved={format_bytes(torch.cuda.memory_reserved())} "
                f"gpu_peak={format_bytes(torch.cuda.max_memory_allocated())}")
    except Exception:
        return "gpu-memory-unavailable"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--backbone", default="convnext_tiny")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, default=CKPT / "oof")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--score-threshold", type=float, default=0.05)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--running-metrics-every", type=int, default=1,
                        help="Report a partial OOF F1 sweep every N completed pairs (0 disables)")
    args = parser.parse_args()
    checkpoint = args.checkpoint or CKPT / f"stage1_fold{args.fold}_{args.backbone}" / "best.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    started = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"fold{args.fold}_{args.backbone}.npz"
    store: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if args.resume and output.exists():
        with np.load(output) as previous:
            for key in {name.rsplit("__", 1)[0] for name in previous.files}:
                store[key] = (previous[f"{key}__boxes"], previous[f"{key}__scores"])
    _, val_indices = fold_split(args.fold)
    print(f"[oof] fold={args.fold} backbone={args.backbone} device={args.device} batch={args.batch}", flush=True)
    print(f"[oof] checkpoint={checkpoint}", flush=True)
    print(f"[oof] checkpoint_sha256={sha256_file(checkpoint)}", flush=True)
    print(f"[oof] output={output} validation_pairs={len(val_indices)} raw_score_threshold={args.score_threshold:.3f}", flush=True)
    print(f"[oof] resume_pairs={len(store)} remaining={len(val_indices) - len(store)}", flush=True)
    print("[oof] loading model...", flush=True)
    model = load_model(checkpoint, device=args.device, backbone=args.backbone)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    print(f"[oof] model loaded parameters={parameters:,} {gpu_memory(args.device)}; starting pair inference", flush=True)
    gt = load_gt()
    completed_this_run = 0
    for position, idx in enumerate(val_indices, start=1):
        key = f"train_{idx:03d}"
        if key in store:
            print(f"[oof] [{position:02d}/{len(val_indices)}] {key} already present; skipped", flush=True)
            continue
        pair_started = time.time()
        print(f"[oof] [{position:02d}/{len(val_indices)}] {key} start gt_boxes={len(gt.get(idx, []))} "
              f"{gpu_memory(args.device)}", flush=True)
        boxes, scores = predict_pair(model, "train", idx, device=args.device, prep_root=PREP,
                                     batch=args.batch, score_thr=args.score_threshold)
        store[key] = (boxes, scores)
        np.savez_compressed(output, **{f"{k}__boxes": v[0] for k, v in store.items()},
                            **{f"{k}__scores": v[1] for k, v in store.items()})
        completed_this_run += 1
        elapsed = time.time() - pair_started
        mean_per_pair = (time.time() - started) / max(1, completed_this_run)
        remaining = len(val_indices) - len(store)
        score_stats = (f"min={float(scores.min()):.3f} median={float(np.median(scores)):.3f} max={float(scores.max()):.3f}"
                       if len(scores) else "empty")
        print(f"[oof] [{position:02d}/{len(val_indices)}] {key} done elapsed={format_seconds(elapsed)} "
              f"boxes={len(boxes)} scores=({score_stats}) saved_pairs={len(store)}/{len(val_indices)} "
              f"artifact={format_bytes(output.stat().st_size)} eta={format_seconds(mean_per_pair * remaining)} "
              f"{gpu_memory(args.device)}", flush=True)
        if args.running_metrics_every and (completed_this_run % args.running_metrics_every == 0 or remaining == 0):
            partial_gt = {name: gt.get(int(name.split("_")[-1]), np.zeros((0, 4), np.float32)) for name in store}
            running_threshold, running = sweep_threshold(store, partial_gt)
            keep = scores >= running_threshold
            pair_tp, pair_fp, pair_fn = match_image(boxes[keep], gt.get(idx, np.zeros((0, 4), np.float32)), scores[keep])
            pair_precision = pair_tp / max(1, pair_tp + pair_fp)
            pair_recall = pair_tp / max(1, pair_tp + pair_fn)
            pair_f1 = 2 * pair_precision * pair_recall / max(1e-9, pair_precision + pair_recall)
            print(f"[oof] pair metric {key} threshold={running_threshold:.2f} gt={len(gt.get(idx, []))} "
                  f"kept={int(keep.sum())} tp={pair_tp} fp={pair_fp} fn={pair_fn} "
                  f"precision={pair_precision:.4f} recall={pair_recall:.4f} f1={pair_f1:.4f}", flush=True)
            print(f"[oof] partial metric pairs={len(store)} threshold={running_threshold:.2f} "
                  f"tp={running['tp']} fp={running['fp']} fn={running['fn']} "
                  f"precision={running['precision']:.4f} recall={running['recall']:.4f} f1={running['f1']:.4f}", flush=True)
    threshold, metrics = sweep_threshold(store, {f"train_{idx:03d}": gt.get(idx, np.zeros((0, 4), np.float32))
                                                 for idx in val_indices})
    metrics["threshold"] = threshold
    output.with_suffix(".json").write_text(json.dumps(metrics, indent=2, sort_keys=True))
    write_manifest(output, args.fold, checkpoint, score_thr=args.score_threshold,
                   backbone=args.backbone, metrics=metrics)
    print(f"[oof] COMPLETE fold={args.fold} pairs={len(store)} elapsed={format_seconds(time.time() - started)}", flush=True)
    print(f"[oof] FINAL threshold={threshold:.2f} tp={metrics['tp']} fp={metrics['fp']} fn={metrics['fn']} "
          f"precision={metrics['precision']:.4f} recall={metrics['recall']:.4f} f1={metrics['f1']:.4f}", flush=True)
    print(f"[oof] artifacts=npz:{output} metrics:{output.with_suffix('.json')} "
          f"manifest:{output.with_suffix('.manifest.json')}", flush=True)


if __name__ == "__main__":
    main()
