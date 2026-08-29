# SwinV2 Kaggle experiment

Run `kaggle_swinv2_train.ipynb` on Kaggle with a GPU accelerator and Internet enabled. Attach the Packaging Material Difference Mining dataset; the notebook discovers it by locating `train_template_000.png`.

This is a single deterministic 80/20 real-pair holdout run, not cross-validation. It retains the PMDM alignment, blur matching, ink-map preprocessing, tile sampling, photo jitter, synthetic data, CenterNet losses, tiled decoding, weighted-box fusion, and global-F1 threshold sweep. It generates 800 synthetic pairs and trains with 600 of them. The encoder is `swinv2_tiny_window8_256.ms_in1k` and uses 768px tiles, batch size 4, and gradient accumulation 2.

Download `/kaggle/working/swinv2_holdout_run` after completion. Its checkpoint directory contains `best.pt`, `last.pt`, `history.json`, `metrics.json`, `validation_candidates_raw.npz`, `test_candidates_raw.npz`, and `submission.csv`. Raw NPZ keys are `<split>_<index>__boxes` with shape `(N,4)` and matching `__scores` with shape `(N,)`; they use 0.01 decode threshold without ink snapping or polarity filtering so they can feed a later scorer.
