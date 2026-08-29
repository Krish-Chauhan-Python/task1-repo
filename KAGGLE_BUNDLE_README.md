# Task1 Kaggle Scorer Bundle

Contents: the five trained inference checkpoints at `checkpoints/stage1_fold{0..4}_convnext_tiny/best.pt`.

This archive intentionally excludes training `last.pt` snapshots, prepared images, OOF predictions, and scorer artifacts. The Kaggle notebook recreates preprocessing and OOF predictions from the attached dataset, then trains the scorer there.
