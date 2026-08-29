"""Generate a standalone Kaggle notebook for OOF generation and scorer training."""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def cell(source: str, kind: str = "code") -> dict:
    return {"cell_type": kind, "metadata": {}, "execution_count": None if kind == "code" else None,
            "outputs": [] if kind == "code" else None, "source": source.splitlines(keepends=True)}


def main() -> None:
    files = {}
    for path in sorted((REPO / "src" / "pmdm").glob("*.py")):
        files[f"src/pmdm/{path.name}"] = path.read_text(encoding="utf-8")
    for name in ("build_oof_candidates.py", "train_scorer.py", "generate_submission.py",
                 "predict_five_fold_ensemble.py"):
        path = REPO / "scripts" / name
        files[f"scripts/{name}"] = path.read_text(encoding="utf-8")
    files["pyproject.toml"] = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    writer = "from pathlib import Path\n\nFILES = " + repr(files) + "\n\nfor relative, content in FILES.items():\n    path = Path('/kaggle/working') / relative\n    path.parent.mkdir(parents=True, exist_ok=True)\n    path.write_text(content, encoding='utf-8')\nprint(f'Wrote {len(FILES)} source files')\n"
    neural_only_cell = (
        "# Neural-only scorer: run this cell alone after preprocessing and all five OOF files exist.\n"
        "# It refreshes only train_scorer.py; it does not download data, preprocess, build OOF, or use classical candidates.\n"
        "from pathlib import Path\nimport os, subprocess, sys\n"
        f"Path('/kaggle/working/scripts/train_scorer.py').write_text({files['scripts/train_scorer.py']!r}, encoding='utf-8')\n"
        "required = [Path('/kaggle/working/work/prep/train/000/t.png')] + [\n"
        "    Path(f'/kaggle/working/checkpoints/oof/fold{fold}_convnext_tiny.npz') for fold in range(5)\n]\n"
        "missing = [str(path) for path in required if not path.exists()]\n"
        "if missing:\n    raise FileNotFoundError('This cell reuses existing artifacts; missing:\\n' + '\\n'.join(missing))\n"
        "os.environ['PMDM_WORK'] = '/kaggle/working/work'\n"
        "os.environ['PMDM_CKPT'] = '/kaggle/working/checkpoints'\n"
        "print('[neural-only] using existing preprocessed pairs and five neural OOF files')\n"
        "command = [sys.executable, '/kaggle/working/scripts/train_scorer.py', '--neural-only',\n"
        "           '--output-dir', '/kaggle/working/checkpoints/scorer_neural_only',\n"
        "           '--epochs', '500', '--progress-every', '25']\n"
        "subprocess.run(command, env=os.environ.copy(), check=True)\n"
        "print('[neural-only] complete; scorer artifacts, if the strict gate passed, are in checkpoints/scorer_neural_only')\n"
    )
    final_ensemble_cell = (
        "# Final submission: raw neural five-fold ensemble only (no scorer, no classical candidates).\n"
        "# This reuses the checkpoints above and prepares test pairs only when they are missing.\n"
        "from pathlib import Path\nimport os, subprocess, sys\n"
        "required = [Path(f'/kaggle/working/checkpoints/stage1_fold{fold}_convnext_tiny/best.pt') for fold in range(5)]\n"
        "missing = [str(path) for path in required if not path.exists()]\n"
        "if missing: raise FileNotFoundError('Missing fold checkpoints:\\n' + '\\n'.join(missing))\n"
        "os.environ['PMDM_DATA'] = str(dataset_root)\n"
        "os.environ['PMDM_WORK'] = '/kaggle/working/work'\n"
        "os.environ['PMDM_CKPT'] = '/kaggle/working/checkpoints'\n"
        "command = [sys.executable, '/kaggle/working/scripts/predict_five_fold_ensemble.py',\n"
        "           '--split', 'test', '--count', '100', '--prepare-missing', '--device', 'cuda',\n"
        "           '--threshold', '0.30', '--output', '/kaggle/working/submission_5fold_raw.csv']\n"
        "subprocess.run(command, env=os.environ.copy(), check=True)\n"
        "print('Submission:', '/kaggle/working/submission_5fold_raw.csv')\n"
    )
    notebook = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python", "version": "3"}},
        "cells": [
            cell("# Task1 — Five-Fold OOF + Candidate Scorer\n\n"
                 "Upload `task1_scorer_kaggle_bundle.zip` to Google Drive, paste its share link below, "
                 "turn on Kaggle Internet, and attach or download the Task1 dataset.\n", "markdown"),
            cell(writer),
            cell("!pip install -q timm opencv-python-headless pandas gdown\n"
                 "import sys\nsys.path.insert(0, '/kaggle/working/src')\n"
                 "import torch, cv2, numpy, pandas, timm\n"
                 "print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())\n"
                 "if torch.cuda.is_available(): print('GPU:', torch.cuda.get_device_name(0))\n"),
            cell("# Public Google Drive sources supplied for this run.\n"
                 "# Direct IDs are required because all five Drive files are named best.pt.\n"
                 "WEIGHT_FILE_IDS = [\n"
                 "    '1euxWy_HBio9M61_Q-qJoTtzfg7777ByP',\n"
                 "    '1bpHpqjCcbZTrHTu9icjQc5PlEVPHh76g',\n"
                 "    '12FYqL7vAjBJT6hfAfa_9OP6E1uQHicy4',\n"
                 "    '1Cr4PHk1jDubP51JXfjcGXVm6NsNNOQKC',\n"
                 "    '1Pa_P-l5WVMC5C7x_UBO6Wjrob7Ukt76v',\n"
                 "]\n"
                 "DATASET_GDRIVE_LINK = 'https://drive.google.com/file/d/1YNcL45LQUBbSE2cOVtAKisWXlPKcadbU/view?usp=drive_link'\n"
                 "EXPECTED_CHECKPOINT_SHA256 = {\n"
                 "    0: '0c8f97bfc781491dee5e5ff5b4b36cfc1e65f6b27b1a71c47086befc0c596425',\n"
                 "    1: '2997249d97db0b15efa4b1179195a44fea5962ad60be9536b8a266331473fd5a',\n"
                 "    2: 'e22a431989507666d8cbde264fadb1ebbc60bf63a6a468da170b3487f8af8ace',\n"
                 "    3: 'abd287086731da7c7d131a7e85c6aac3d0cfe9594c30e417878e8f728863c48c',\n"
                 "    4: '2e9dc8f5f0e8e56ebf38e90d5a4c306838064ca978c6905147a2ff697285837e',\n"
                 "}\n"
                 "\nfrom pathlib import Path\nimport gdown, hashlib, os, shutil\n"
                 "weights_download = Path('/kaggle/working/weights_download')\n"
                 "print('Downloading five checkpoint files from Google Drive...')\n"
                 "for file_id in WEIGHT_FILE_IDS:\n"
                 "    destination = weights_download / f'{file_id}.pt'\n"
                 "    destination.parent.mkdir(parents=True, exist_ok=True)\n"
                 "    result = gdown.download(id=file_id, output=str(destination), quiet=False, use_cookies=False)\n"
                 "    if result is None or not destination.exists(): raise FileNotFoundError(f'Failed to download Drive file {file_id}')\n"
                 "def sha256(path):\n"
                 "    digest = hashlib.sha256()\n"
                 "    with open(path, 'rb') as handle:\n"
                 "        for block in iter(lambda: handle.read(1024 * 1024), b''): digest.update(block)\n"
                 "    return digest.hexdigest()\n"
                 "downloaded = {sha256(path): path for path in weights_download.rglob('*') if path.is_file()}\n"
                 "for fold, digest in EXPECTED_CHECKPOINT_SHA256.items():\n"
                 "    if digest not in downloaded: raise FileNotFoundError(f'Checkpoint hash for fold {fold} was not downloaded')\n"
                 "    target = Path('/kaggle/working/checkpoints') / f'stage1_fold{fold}_convnext_tiny' / 'best.pt'\n"
                 "    target.parent.mkdir(parents=True, exist_ok=True)\n"
                 "    shutil.copy2(downloaded[digest], target)\n"
                 "    print(f'[weights] fold {fold}: {target.name} sha256={digest[:12]}...')\n"
                 "if DATASET_GDRIVE_LINK.strip():\n"
                 "    dataset_zip = '/kaggle/working/task1_dataset.zip'\n"
                 "    print('Downloading dataset...')\n"
                 "    gdown.download(DATASET_GDRIVE_LINK, dataset_zip, quiet=False, fuzzy=True)\n"
                 "    !unzip -q {dataset_zip} -d /kaggle/working/data\n"
                 "dataset_markers = list(Path('/kaggle').rglob('train.csv'))\n"
                 "if not dataset_markers:\n    raise FileNotFoundError('Attach the Task1 dataset to Kaggle or set DATASET_GDRIVE_LINK')\n"
                 "dataset_root = dataset_markers[0].parent.parent\n"
                 "print('Dataset root:', dataset_root)\n"
                 "print('Bundle checkpoints:', sorted(str(p) for p in Path('/kaggle/working/checkpoints').glob('stage1_fold*/best.pt')))\n"),
            cell("import os, sys\n"
                 "os.environ['PMDM_DATA'] = str(dataset_root)\n"
                 "os.environ['PMDM_WORK'] = '/kaggle/working/work'\n"
                 "os.environ['PMDM_CKPT'] = '/kaggle/working/checkpoints'\n"
                 "sys.path.insert(0, '/kaggle/working/src')\n"
                 "from pmdm.config import N_TRAIN\n"
                 "from pmdm.preprocess import preprocess_pair\n"
                 "for idx in range(N_TRAIN):\n"
                 "    info = preprocess_pair('train', idx)\n"
                 "    if idx % 10 == 0 or idx == N_TRAIN - 1:\n"
                 "        print(f'[prep] {idx + 1}/{N_TRAIN} mode={info[\"mode\"]} blur_sigma={info[\"blur_sigma\"]}')\n"
                 "print('[prep] train preprocessing complete')\n"),
            cell("import os, subprocess, sys\n"
                 "base_env = os.environ.copy()\n"
                 "for fold in range(5):\n"
                 "    print(f'\\n========== BUILDING OOF FOLD {fold} ==========', flush=True)\n"
                 "    command = [sys.executable, '/kaggle/working/scripts/build_oof_candidates.py',\n"
                 "               '--fold', str(fold), '--device', 'cuda', '--running-metrics-every', '1']\n"
                 "    subprocess.run(command, env=base_env, check=True)\n"
                 "print('All five OOF artifacts complete.')\n"),
            cell("import os, subprocess, sys\n"
                 "command = [sys.executable, '/kaggle/working/scripts/train_scorer.py',\n"
                 "           '--epochs', '500', '--progress-every', '25']\n"
                 "subprocess.run(command, env=os.environ.copy(), check=True)\n"
                 "print('Scorer run complete. Inspect the gate result above.')\n"),
            cell(neural_only_cell),
            cell(final_ensemble_cell),
            cell("# Download scorer artifacts from Kaggle after the run.\n"
                 "!cd /kaggle/working && zip -rq task1_scorer_artifacts.zip checkpoints/scorer checkpoints/oof\n"
                 "print('/kaggle/working/task1_scorer_artifacts.zip')\n"),
        ],
    }
    target = REPO / "kaggle_scorer_notebook.ipynb"
    target.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
