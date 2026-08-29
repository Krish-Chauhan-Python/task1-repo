# Five-Fold Scorer Runbook

The scorer must never see a detector prediction from a model that trained on that pair. Generate one OOF artifact per completed fold, then run the scorer only after all five artifacts exist.

Set the local paths once in PowerShell:

```powershell
$env:PMDM_DATA = 'C:\AltairProjects\TestingCyberAI\Task1\PackagingMaterialDifferenceMiningDataset'
$env:PMDM_WORK = 'C:\AltairProjects\TestingCyberAI\task1-repo\work'
$env:PMDM_CKPT = 'C:\AltairProjects\TestingCyberAI\task1-repo\checkpoints'
$py = 'C:\Users\Hi Krish\miniconda3\envs\packaging-diff\python.exe'
```

For each finished checkpoint, generate its OOF candidates. Folds 0, 1, and 3 can be processed now; wait for folds 2 and 4 to finish.

```powershell
& $py scripts\build_oof_candidates.py --fold 0 --device cuda
& $py scripts\build_oof_candidates.py --fold 1 --device cuda
& $py scripts\build_oof_candidates.py --fold 2 --device cuda
& $py scripts\build_oof_candidates.py --fold 3 --device cuda
& $py scripts\build_oof_candidates.py --fold 4 --device cuda
```

Each command creates `checkpoints/oof/foldN_convnext_tiny.npz`, metrics JSON, and a checkpoint-hashed manifest. Re-run an interrupted fold with `--resume`.

After all five files exist, cross-fit and gate the scorer:

```powershell
& $py scripts\train_scorer.py
```

The command writes `checkpoints/scorer/` only when scored neural/classical fusion beats the best raw baseline by at least 0.005 global F1 without losing more than 0.02 small-box recall. Otherwise it prints the report and preserves raw-confidence inference.

If adopted, generate test predictions with all five models:

```powershell
& $py scripts\generate_submission.py --scorer auto --folds 0,1,2,3,4 --device cuda --output submission_scored.csv
```

The scorer filters each neural and classical proposal before WBF. If the scorer artifact is absent, corrupt, or incompatible, submission generation falls back to the normal raw-confidence fold-0 pipeline.
