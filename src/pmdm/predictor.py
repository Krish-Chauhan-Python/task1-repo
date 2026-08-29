"""Task1 predictor adapter — Integration Plan Phase 3.

Wraps the existing Task1 inference pipeline (preprocessing -> tiled inference ->
decode -> WBF -> polarity filter -> ink snapping) into a clean interface that
produces CyberAI-compatible Candidate objects.

Non-negotiable constraints:
  - Does not change the trained model architecture.
  - Does not change Task1 preprocessing.
  - Uses the original 768px tiled inference.
  - Keeps all coordinates in template-image pixel space.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .candidates import Candidate, candidates_from_arrays
from .config import CKPT, PREP, STRIDE, TILE
from .infer import load_model, predict_pair, predict_prepared_arrays

logger = logging.getLogger(__name__)


class Task1Predictor:
    """Adapter around the existing Task1 neural inference path.

    Loads the checkpoint once and reuses it across multiple pair predictions.
    Converts raw (boxes, scores) output into Candidate objects.
    """

    def __init__(
        self,
        checkpoint_path: Optional[Path] = None,
        backbone: str = "convnext_tiny",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        prep_root: Optional[Path] = None,
        tile: int = TILE,
        stride: int = STRIDE,
        score_thr: float = 0.05,
        use_snap: bool = True,
        use_polarity: bool = True,
    ):
        self.backbone = backbone
        self.device = device
        self.prep_root = prep_root or PREP
        self.tile = tile
        self.stride = stride
        self.score_thr = score_thr
        self.use_snap = use_snap
        self.use_polarity = use_polarity

        # Resolve checkpoint path
        if checkpoint_path is None:
            checkpoint_path = Path(CKPT) / f"stage1_fold0_{backbone}" / "best.pt"
        self.checkpoint_path = checkpoint_path

        # Load model
        self._model = None

    @property
    def model(self):
        """Lazy model loading — loads on first prediction call."""
        if self._model is None:
            logger.info("Loading checkpoint: %s", self.checkpoint_path)
            self._model = load_model(
                self.checkpoint_path,
                device=self.device,
                backbone=self.backbone,
            )
            logger.info("Model loaded on %s", self.device)
        return self._model

    def predict_raw(
        self,
        split: str,
        idx: int,
        offsets: tuple[int, ...] = (0,),
        batch: int = 4,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run the original Task1 inference, returning (boxes, scores).

        This is the raw pipeline output: preprocessed tiles -> model forward ->
        decode -> WBF -> polarity filter -> ink snapping.
        """
        boxes, scores = predict_pair(
            self.model,
            split=split,
            idx=idx,
            device=self.device,
            prep_root=self.prep_root,
            tile=self.tile,
            stride=self.stride,
            batch=batch,
            score_thr=self.score_thr,
            offsets=offsets,
            use_snap=self.use_snap,
            use_polarity=self.use_polarity,
        )
        return boxes, scores

    def predict(
        self,
        split: str,
        idx: int,
        offsets: tuple[int, ...] = (0,),
        batch: int = 4,
    ) -> list[Candidate]:
        """Run inference and return a list of Candidate objects.

        Each candidate has:
          - pair_id: "{split}_{idx:03d}"
          - integer box in template pixel space
          - confidence score
          - source label "task1_neural"
        """
        pair_id = f"{split}_{idx:03d}"
        boxes, scores = self.predict_raw(split, idx, offsets, batch)

        candidates = candidates_from_arrays(
            pair_id=pair_id,
            boxes=boxes,
            scores=scores,
            source="task1_neural",
        )

        logger.debug(
            "Pair %s: %d candidates (score range %.3f–%.3f)",
            pair_id,
            len(candidates),
            float(scores.min()) if len(scores) else 0,
            float(scores.max()) if len(scores) else 0,
        )
        return candidates

    def predict_batch(
        self,
        pairs: list[tuple[str, int]],
        offsets: tuple[int, ...] = (0,),
        batch: int = 4,
    ) -> dict[str, list[Candidate]]:
        """Run inference on multiple pairs, returning candidates keyed by pair_id."""
        results: dict[str, list[Candidate]] = {}
        for split, idx in pairs:
            pair_id = f"{split}_{idx:03d}"
            try:
                candidates = self.predict(split, idx, offsets, batch)
                results[pair_id] = candidates
            except Exception as e:
                logger.error("Failed to predict pair %s: %s", pair_id, e)
                results[pair_id] = []
        return results

    def info(self) -> dict:
        """Return metadata about this predictor for packaging."""
        return {
            "type": "task1_neural",
            "backbone": self.backbone,
            "checkpoint_path": str(self.checkpoint_path),
            "tile": self.tile,
            "stride": self.stride,
            "score_thr": self.score_thr,
            "use_snap": self.use_snap,
            "use_polarity": self.use_polarity,
            "device": self.device,
        }


class MultiModelPredictor:
    """Ensemble predictor that runs multiple fold models and merges with WBF.

    Follows the same pattern as predict_test in modal_app.py.
    """

    def __init__(
        self,
        checkpoint_paths: list[Path],
        backbone: str = "convnext_tiny",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        prep_root: Optional[Path] = None,
        tile: int = TILE,
        stride: int = STRIDE,
        score_thr: float = 0.05,
    ):
        self.predictors = [
            Task1Predictor(
                checkpoint_path=p,
                backbone=backbone,
                device=device,
                prep_root=prep_root,
                tile=tile,
                stride=stride,
                score_thr=score_thr,
                use_snap=False,  # WBF first, then postprocess
                use_polarity=False,
            )
            for p in checkpoint_paths
        ]
        self.prep_root = prep_root or PREP

    def predict(
        self,
        split: str,
        idx: int,
        offsets: tuple[int, ...] = (0,),
        batch: int = 4,
    ) -> list[Candidate]:
        """Run all models, merge with WBF, then postprocess."""
        from .decode import postprocess, wbf
        from .preprocess import load_prepared

        boxes_all, scores_all = [], []
        for pred in self.predictors:
            boxes, scores = pred.predict_raw(split, idx, offsets, batch)
            if len(boxes):
                boxes_all.append(boxes)
                scores_all.append(scores)

        if boxes_all:
            boxes = np.concatenate(boxes_all)
            scores = np.concatenate(scores_all)
            boxes, scores = wbf(boxes, scores)
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)
            scores = np.zeros(0, dtype=np.float32)

        # Apply postprocessing
        _, _, tn, pn = load_prepared(split, idx, self.prep_root)
        boxes, scores = postprocess(boxes, scores, tn, pn)

        pair_id = f"{split}_{idx:03d}"
        return candidates_from_arrays(pair_id, boxes, scores, source="task1_neural_ensemble")


class RawFiveFoldEnsemblePredictor:
    """Raw neural five-fold ensemble with one final WBF/postprocess pass.

    No scorer and no classical branch are used. Dataset-pair prediction expects
    existing prepared images; :meth:`predict_files` preprocesses an explicit
    template/photo pair in memory and therefore needs no dataset index.
    """
    def __init__(self, checkpoint_paths: list[Path], backbone: str = "convnext_tiny",
                 device: str = "cuda" if torch.cuda.is_available() else "cpu",
                 prep_root: Optional[Path] = None, score_thr: float = 0.05,
                 tile: int = TILE, stride: int = STRIDE):
        if len(checkpoint_paths) != 5:
            raise ValueError(f"Expected exactly five fold checkpoints, got {len(checkpoint_paths)}")
        missing = [str(path) for path in checkpoint_paths if not path.exists()]
        if missing:
            raise FileNotFoundError("Missing ensemble checkpoints: " + ", ".join(missing))
        self.checkpoint_paths = checkpoint_paths
        self.backbone, self.device = backbone, device
        self.prep_root, self.score_thr = prep_root or PREP, score_thr
        self.tile, self.stride = tile, stride
        self._models = None

    @property
    def models(self):
        if self._models is None:
            self._models = [load_model(path, self.device, self.backbone) for path in self.checkpoint_paths]
        return self._models

    def _predict_arrays(self, t: np.ndarray, p: np.ndarray, tn: np.ndarray, pn: np.ndarray,
                        batch: int = 4) -> tuple[np.ndarray, np.ndarray]:
        from .decode import postprocess, wbf
        boxes_all, scores_all = [], []
        for model in self.models:
            boxes, scores = predict_prepared_arrays(model, t, p, tn, pn, self.device, self.tile, self.stride,
                                                    batch, self.score_thr, use_snap=False, use_polarity=False)
            if len(boxes):
                boxes_all.append(boxes)
                scores_all.append(scores)
        if not boxes_all:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
        boxes, scores = wbf(np.concatenate(boxes_all), np.concatenate(scores_all))
        return postprocess(boxes, scores, tn, pn, use_snap=True, use_polarity=True)

    def predict_raw(self, split: str, idx: int, batch: int = 4) -> tuple[np.ndarray, np.ndarray]:
        from .preprocess import load_prepared
        t, p, tn, pn = load_prepared(split, idx, self.prep_root)
        return self._predict_arrays(t, p, tn, pn, batch)

    def predict(self, split: str, idx: int, batch: int = 4) -> list[Candidate]:
        boxes, scores = self.predict_raw(split, idx, batch)
        return candidates_from_arrays(f"{split}_{idx:03d}", boxes, scores, "task1_neural_ensemble")

    def predict_files(self, template_path: Path, photo_path: Path, batch: int = 4) -> list[Candidate]:
        """Predict one arbitrary same-size template/photo pair without writing prep files."""
        import cv2
        from .preprocess import align, local_norm, match_blur
        template = cv2.imread(str(template_path), cv2.IMREAD_COLOR)
        photo = cv2.imread(str(photo_path), cv2.IMREAD_COLOR)
        if template is None or photo is None:
            raise FileNotFoundError(f"Could not read {template_path} or {photo_path}")
        if template.shape != photo.shape:
            raise ValueError(f"Template/photo dimensions differ: {template.shape} vs {photo.shape}")
        photo, _ = align(template, photo)
        matched, _ = match_blur(template, photo)
        boxes, scores = self._predict_arrays(matched, photo, local_norm(matched), local_norm(photo), batch)
        return candidates_from_arrays(f"files_{template_path.stem}", boxes, scores, "task1_neural_ensemble")

    def info(self) -> dict:
        return {"type": "task1_raw_five_fold_ensemble", "checkpoints": [str(p) for p in self.checkpoint_paths],
                "backbone": self.backbone, "device": self.device, "score_thr": self.score_thr}


class ScoredEnsemblePredictor:
    """Score individual neural/classical proposals before weighted-box fusion.

    This deliberately differs from :class:`MultiModelPredictor`: its per-model
    postprocessing matches the OOF candidates used to train the scorer.
    """
    def __init__(self, checkpoint_paths: list[Path], scorer, threshold: float,
                 backbone: str = "convnext_tiny", device: str = "cuda",
                 prep_root: Optional[Path] = None, include_classical: bool = True):
        self.predictors = [Task1Predictor(checkpoint_path=path, backbone=backbone, device=device,
                                          prep_root=prep_root, score_thr=0.05,
                                          use_snap=True, use_polarity=True)
                           for path in checkpoint_paths]
        self.scorer = scorer
        self.threshold = threshold
        self.prep_root = prep_root or PREP
        self.include_classical = include_classical
        self._classical = None

    def predict(self, split: str, idx: int) -> list[Candidate]:
        from .decode import wbf
        from .candidates import candidates_to_arrays, filter_candidates
        rows: list[Candidate] = []
        for predictor in self.predictors:
            scored = self.scorer.score_candidates(predictor.predict(split, idx), split, idx, self.prep_root)
            rows.extend(filter_candidates(scored, min_confidence=self.threshold))
        if self.include_classical:
            if self._classical is None:
                from .classical_branch import ClassicalBranch
                self._classical = ClassicalBranch(prep_root=self.prep_root)
            scored = self.scorer.score_candidates(self._classical.predict(split, idx), split, idx, self.prep_root)
            rows.extend(filter_candidates(scored, min_confidence=self.threshold))
        boxes, scores = candidates_to_arrays(rows)
        boxes, scores = wbf(boxes, scores)
        return candidates_from_arrays(f"{split}_{idx:03d}", boxes, scores, "task1_neural_ensemble")
