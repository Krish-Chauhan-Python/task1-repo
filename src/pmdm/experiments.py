"""Single-holdout backbone experiments used by the standalone Kaggle notebooks."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import CKPT, N_TEST, N_TRAIN, PREP, SYNTH, WEIGHT_DECAY
from .dataset import GroupedSampler, PairTileDataset
from .decode import postprocess
from .infer import predict_pair
from .metric import sweep_threshold, write_submission
from .model import build_detector
from .train import build_gt, load_synth_gt
from .losses import total_loss


def _inference_stride(tile: int) -> int:
    """Use patch-aligned overlap for DINO tiles and the PMDM default otherwise."""
    return {700: 518, 756: 560}.get(tile, 576)


def set_seed(seed: int = 2026) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def holdout_indices(seed: int = 2026, validation_fraction: float = 0.2) -> tuple[list[int], list[int]]:
    order = np.random.RandomState(seed).permutation(N_TRAIN)
    n_val = int(round(N_TRAIN * validation_fraction))
    val = sorted(int(i) for i in order[:n_val])
    train = sorted(int(i) for i in order[n_val:])
    return train, val


def _state_dict(model):
    return model.module.state_dict() if hasattr(model, "module") else model.state_dict()


def train_holdout(*, backbone: str, out_dir: Path | None = None, epochs: int = 40,
                  batch: int = 4, accumulation: int = 2, tile: int = 768,
                  samples_per_pair: int = 8, n_synth: int = 4000, lr: float = 3e-4,
                  num_workers: int = 4, eval_every: int = 5, seed: int = 2026,
                  device: str = "cuda") -> dict:
    """Train one reproducible 80/20 real-data holdout experiment."""
    set_seed(seed)
    out_dir = Path(out_dir or CKPT / f"holdout_{backbone.replace('.', '_')}")
    out_dir.mkdir(parents=True, exist_ok=True)
    train_idx, val_idx = holdout_indices(seed)
    items = [("train", i) for i in train_idx]
    synth_gt = load_synth_gt()
    if n_synth:
        chosen = sorted(synth_gt)[:n_synth]
        if len(chosen) < n_synth:
            raise RuntimeError(f"Requested {n_synth} synthetic pairs, found {len(chosen)}")
        items.extend(("synth", i) for i in chosen)
    gt = build_gt(items + [("train", i) for i in val_idx], synth_gt)
    ds = PairTileDataset(items, gt, samples_per_pair=samples_per_pair, tile=tile, prep_root=PREP)
    sampler = GroupedSampler(len(items), samples_per_pair, seed=seed)
    dl = DataLoader(ds, batch_size=batch, sampler=sampler, num_workers=num_workers,
                    pin_memory=True, drop_last=True, persistent_workers=num_workers > 0)
    model = build_detector(backbone, pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = max(1, int(np.ceil(len(dl) / accumulation)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_epoch,
                                                pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled="cuda" in device)
    history, best_f1 = [], -1.0
    opt.zero_grad(set_to_none=True)
    for epoch in range(epochs):
        model.train(); sampler.set_epoch(epoch); started = time.time(); totals = {}
        for step, batch_data in enumerate(dl):
            a, b = batch_data["a"].to(device, non_blocking=True), batch_data["b"].to(device, non_blocking=True)
            targets = {k: v.to(device, non_blocking=True) for k, v in batch_data.items() if k not in ("a", "b")}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled="cuda" in device):
                losses = total_loss(model(a, b), targets)
                loss = losses["total"] / accumulation
            scaler.scale(loss).backward()
            if (step + 1) % accumulation == 0 or step == len(dl) - 1:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            for key, value in losses.items(): totals[key] = totals.get(key, 0.0) + float(value.detach())
        record = {"epoch": epoch, "seconds": round(time.time() - started, 1),
                  **{k: v / max(1, len(dl)) for k, v in totals.items()}}
        if (epoch + 1) % eval_every == 0 or epoch == epochs - 1:
            model.eval(); candidates, gt_eval = {}, {}
            for idx in val_idx:
                boxes, scores = predict_pair(model, "train", idx, device=device, tile=tile,
                                              stride=_inference_stride(tile), score_thr=0.01,
                                              use_snap=False, use_polarity=False)
                candidates[f"train_{idx:03d}"] = (boxes, scores); gt_eval[f"train_{idx:03d}"] = gt[("train", idx)]
            threshold, metrics = sweep_threshold(candidates, gt_eval)
            record.update(metrics); record["threshold"] = threshold
            if metrics["f1"] >= best_f1:
                best_f1 = metrics["f1"]
                torch.save({"model": _state_dict(model), "backbone": backbone, "tile": tile,
                            "threshold": threshold, "metric": record}, out_dir / "best.pt")
        history.append(record)
        torch.save({"model": _state_dict(model), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "history": history, "backbone": backbone, "tile": tile}, out_dir / "last.pt")
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        print(f"epoch {epoch}: {record}", flush=True)
    return {"out_dir": str(out_dir), "best_f1": best_f1, "train_indices": train_idx, "val_indices": val_idx}


def export_candidates(*, model, split: str, indices: list[int], out_path: Path, tile: int,
                      device: str = "cuda", raw: bool = True) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    result = {}
    for idx in indices:
        boxes, scores = predict_pair(model, split, idx, device=device, tile=tile,
                                    stride=_inference_stride(tile), score_thr=0.01,
                                    use_snap=not raw, use_polarity=not raw)
        result[f"{split}_{idx:03d}"] = (boxes, scores)
    np.savez_compressed(out_path,
                        **{f"{key}__boxes": value[0] for key, value in result.items()},
                        **{f"{key}__scores": value[1] for key, value in result.items()})
    return result


def export_holdout_run(*, checkpoint: Path, backbone: str, out_dir: Path, tile: int,
                       device: str = "cuda", seed: int = 2026) -> dict:
    from .infer import load_model
    model = load_model(checkpoint, device=device, backbone=backbone)
    _, val_idx = holdout_indices(seed)
    val = export_candidates(model=model, split="train", indices=val_idx,
                            out_path=out_dir / "validation_candidates_raw.npz", tile=tile, device=device)
    gt = build_gt([("train", i) for i in val_idx])
    threshold, metrics = sweep_threshold(val, {f"train_{i:03d}": gt[("train", i)] for i in val_idx})
    test = export_candidates(model=model, split="test", indices=list(range(N_TEST)),
                             out_path=out_dir / "test_candidates_raw.npz", tile=tile, device=device)
    display = {}
    for key, (boxes, scores) in test.items():
        from .preprocess import load_prepared
        _, _, tn, pn = load_prepared("test", int(key.split("_")[-1]))
        display[key] = postprocess(boxes, scores, tn, pn)
    write_submission({f"template/test_template_{int(k.split('_')[-1]):03d}.png": v for k, v in display.items()},
                     threshold, out_dir / "submission.csv")
    report = {"backbone": backbone, "tile": tile, "threshold": threshold, "validation": metrics,
              "raw_candidate_schema": "<split>_<index>__boxes (N,4), <split>_<index>__scores (N,)"}
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    return report
