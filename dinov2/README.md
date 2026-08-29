# DINOv2 Kaggle experiment

Run `kaggle_dinov2_train.ipynb` on Kaggle with a GPU accelerator and Internet enabled. Attach the Packaging Material Difference Mining dataset; the notebook discovers it by locating `train_template_000.png`.

This is a single deterministic 80/20 real-pair holdout run, not cross-validation. It retains the PMDM alignment, blur matching, ink-map preprocessing, tile sampling, photo jitter, synthetic data, CenterNet losses, tiled decoding, weighted-box fusion, and global-F1 threshold sweep. It generates 800 synthetic pairs and trains with 600 of them. The encoder is `vit_small_patch14_dinov2.lvd142m`; it receives pretrained-normalized RGB while the existing ink features remain in the detector stem. The P100 configuration uses 700px tiles (50 x 14px DINO patches), 518px inference stride, batch size 1, gradient accumulation 8, and encoder gradient checkpointing.

Download `/kaggle/working/dinov2_holdout_run` after completion. Its checkpoint directory contains `best.pt`, `last.pt`, `history.json`, `metrics.json`, `validation_candidates_raw.npz`, `test_candidates_raw.npz`, and `submission.csv`. Raw NPZ keys are `<split>_<index>__boxes` with shape `(N,4)` and matching `__scores` with shape `(N,)`; they use 0.01 decode threshold without ink snapping or polarity filtering so they can feed a later scorer.
