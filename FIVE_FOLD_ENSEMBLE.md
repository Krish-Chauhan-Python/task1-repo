# Raw five-fold ensemble

This is the final inference path: it uses all five trained neural fold
checkpoints, merges their raw detections with weighted-box fusion (WBF), then
applies Task1's polarity and ink-snap postprocessing once.  It intentionally
does **not** use the rejected candidate scorer or classical proposals.

## Dataset submission

From the repository root in PowerShell:

```powershell
$env:PMDM_DATA = 'C:\AltairProjects\TestingCyberAI\Task1\PackagingMaterialDifferenceMiningDataset'
$env:PMDM_WORK = (Resolve-Path 'work').Path
$env:PMDM_CKPT = (Resolve-Path 'checkpoints').Path
& 'C:\Users\Hi Krish\miniconda3\envs\packaging-diff\python.exe' scripts\predict_five_fold_ensemble.py --split test --count 100 --prepare-missing --device cuda --batch 2 --threshold 0.30 --output submission_5fold_raw.csv
```

`--prepare-missing` preprocesses only pairs that are absent from `work/prep`.
The resulting CSV is ready for Task1 submission.

## Any template/photo pair

Both input images must have the same dimensions.  The command aligns and
preprocesses the pair in memory, and writes boxes and scores to JSON:

```powershell
& 'C:\Users\Hi Krish\miniconda3\envs\packaging-diff\python.exe' scripts\predict_five_fold_ensemble.py --template 'C:\path\template.png' --photo 'C:\path\photo.png' --device cuda --batch 2 --threshold 0.30 --output pair_predictions.json
```

## Validation metric

Run the leakage-safe OOF evaluator:

```powershell
& 'C:\Users\Hi Krish\miniconda3\envs\packaging-diff\python.exe' scripts\predict_five_fold_ensemble.py --evaluate-oof --oof-dir checkpoints\task1_scorer_artifacts\checkpoints\oof
```

It reports F1 0.90488, precision 0.90714 and recall 0.90263 at threshold
0.30. This is the honest validation estimate: each training image is predicted
only by the model that did not train on it.

Do not treat `--evaluate-train --allow-leaky-evaluation` as a validation
score. It runs all five models on training images, so four models have seen
each image during training; it is only a pipeline sanity check.
