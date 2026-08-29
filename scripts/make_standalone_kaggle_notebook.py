"""Generate standalone Kaggle notebook with embedded pmdm source code.

Allows running complete 5-fold training on Kaggle with ZERO external code dependencies:
Cell 1 automatically writes out all src/pmdm/*.py files and scripts.
"""
import json
from pathlib import Path

repo_dir = Path(__file__).resolve().parents[1]
src_dir = repo_dir / "src" / "pmdm"
scripts_dir = repo_dir / "scripts"

# Read all source files
src_files = {}
for p in sorted(src_dir.glob("*.py")):
    src_files[f"src/pmdm/{p.name}"] = p.read_text(encoding="utf-8")

# Read pyproject.toml
pyproject_path = repo_dir / "pyproject.toml"
if pyproject_path.exists():
    src_files["pyproject.toml"] = pyproject_path.read_text(encoding="utf-8")

# Read key scripts
script_files = {}
for script_name in ["score_all_images.py", "validate_dataset.py", "export_bundle.py",
                     "evaluate_branches.py", "train_scorer.py", "generate_submission.py"]:
    sp = scripts_dir / script_name
    if sp.exists():
        script_files[f"scripts/{script_name}"] = sp.read_text(encoding="utf-8")

# Build self-extracting code block for Cell 1
code_writer_lines = [
    "# Step 1: Write all PMDM package source files into /kaggle/working\n",
    "import os\n",
    "from pathlib import Path\n",
    "\n",
    "os.makedirs('/kaggle/working/src/pmdm', exist_ok=True)\n",
    "os.makedirs('/kaggle/working/scripts', exist_ok=True)\n",
    "\n",
    "FILES = {}\n",
]

# Add source files to FILES dictionary
for rel_path, content in {**src_files, **script_files}.items():
    code_writer_lines.append(f"FILES[{repr(rel_path)}] = {repr(content)}\n")

code_writer_lines.extend([
    "\n",
    "for rel_path, text in FILES.items():\n",
    "    target = Path('/kaggle/working') / rel_path\n",
    "    target.parent.mkdir(parents=True, exist_ok=True)\n",
    "    target.write_text(text, encoding='utf-8')\n",
    "\n",
    "print(f'Successfully wrote {len(FILES)} source files to /kaggle/working')\n",
])

nb = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Packaging Material Difference Mining — Standalone 5-Fold Kaggle Notebook\n",
                "\n",
                "This is a **standalone notebook**. All Python source code is embedded in Cell 1. You **only** need to provide your dataset Google Drive link in Cell 3!\n",
                "\n",
                "## Kaggle Settings:\n",
                "1. Accelerator: Select **GPU T4 x2** or **GPU P100**.\n",
                "2. Internet: Turn **Internet ON**.\n",
                "3. Google Drive: Paste your dataset share link in Cell 3, then click **Run All**."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": code_writer_lines
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Step 2: Install required dependencies & PMDM package\n",
                "!pip install -q timm opencv-python-headless pandas numpy gdown\n",
                "!pip install -e /kaggle/working\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Step 3: Download dataset from Google Drive OR auto-detect Kaggle Input Dataset\n",
                "import os, shutil\n",
                "from pathlib import Path\n",
                "\n",
                "GDRIVE_LINK = \"YOUR_GOOGLE_DRIVE_LINK_HERE\"\n",
                "\n",
                "# 1. Download from Google Drive if link is provided\n",
                "if \"YOUR_GOOGLE_DRIVE_LINK\" not in GDRIVE_LINK and GDRIVE_LINK.strip():\n",
                "    import gdown\n",
                "    zip_path = \"/kaggle/working/dataset.zip\"\n",
                "    print(\"Downloading dataset from Google Drive...\")\n",
                "    gdown.download(GDRIVE_LINK, zip_path, quiet=False, fuzzy=True)\n",
                "    if os.path.exists(zip_path):\n",
                "        !unzip -q {zip_path} -d /kaggle/working/data/\n",
                "\n",
                "# 2. Auto-search /kaggle/input for any zip file attached in Kaggle\n",
                "input_zips = list(Path(\"/kaggle/input\").rglob(\"*.zip\"))\n",
                "for z in input_zips:\n",
                "    print(f\"Found dataset zip in Kaggle input: {z}. Unzipping...\")\n",
                "    !unzip -q \"{z}\" -d /kaggle/working/data/\n",
                "\n",
                "# 3. Verify dataset root location\n",
                "found = list(Path(\"/kaggle\").rglob(\"train_template_000.png\"))\n",
                "if found:\n",
                "    actual_root = str(found[0].parent.parent.parent)\n",
                "    print(f\"[OK] DATASET READY AT: {actual_root}\")\n",
                "    os.environ[\"PMDM_DATA\"] = actual_root\n",
                "else:\n",
                "    print(\"[WARN] train_template_000.png NOT FOUND yet!\")\n",
                "    print(\"Contents of /kaggle/input:\")\n",
                "    !ls -la /kaggle/input/\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Step 4: Set up environment and paths\n",
                "import os\n",
                "import sys\n",
                "from pathlib import Path\n",
                "\n",
                "os.environ[\"PMDM_DATA\"] = \"/kaggle/working/data/Task1/PackagingMaterialDifferenceMiningDataset\"\n",
                "\n",
                "os.environ[\"PMDM_WORK\"] = \"/kaggle/working/work\"\n",
                "os.environ[\"PMDM_CKPT\"] = \"/kaggle/working/checkpoints\"\n",
                "\n",
                "if \"/kaggle/working/src\" not in sys.path:\n",
                "    sys.path.insert(0, \"/kaggle/working/src\")\n",
                "if \"/kaggle/working\" not in sys.path:\n",
                "    sys.path.insert(0, \"/kaggle/working\")\n",
                "\n",
                "import torch\n",
                "print(f\"PyTorch version: {torch.__version__}\")\n",
                "print(f\"CUDA available: {torch.cuda.is_available()}\")\n",
                "if torch.cuda.is_available():\n",
                "    print(f\"Device: {torch.cuda.get_device_name(0)}\")\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Step 5: Run Stage 0 Preprocessing over all 300 image pairs\n",
                "import sys, os\n",
                "from pathlib import Path\n",
                "sys.path.insert(0, \"/kaggle/working/src\")\n",
                "sys.path.insert(0, \"/kaggle/working\")\n",
                "\n",
                "import pmdm.config\n",
                "import importlib\n",
                "importlib.reload(pmdm.config)\n",
                "\n",
                "from pmdm.preprocess import preprocess_pair\n",
                "from pmdm.config import N_TRAIN, N_TEST\n",
                "\n",
                "print(\"Starting Stage 0 Preprocessing (alignment, blur matching, ink maps)...\")\n",
                "for split, n in [(\"train\", N_TRAIN), (\"test\", N_TEST)]:\n",
                "    for idx in range(n):\n",
                "        # Explicitly pass the exact path to bypass any Jupyter kernel module caching\n",
                "        info = preprocess_pair(split, idx, root=Path(\"/kaggle/working/data/Task1/PackagingMaterialDifferenceMiningDataset\"))\n",
                "        if idx % 50 == 0:\n",
                "            print(f\"  {split} {idx}/{n} mode={info['mode']} sigma={info['blur_sigma']}\")\n",
                "print(\"Stage 0 Preprocessing complete!\")\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Step 6: Train all 5 Folds (SiamCenterNet - ConvNeXt-Tiny)\n",
                "import sys, os\n",
                "os.environ[\"PMDM_DATA\"] = \"/kaggle/working/data/Task1/PackagingMaterialDifferenceMiningDataset\"\n",
                "os.environ[\"PMDM_WORK\"] = \"/kaggle/working/work\"\n",
                "os.environ[\"PMDM_CKPT\"] = \"/kaggle/working/checkpoints\"\n",
                "sys.path.insert(0, \"/kaggle/working/src\")\n",
                "sys.path.insert(0, \"/kaggle/working\")\n",
                "\n",
                "import pmdm.config\n",
                "import importlib\n",
                "importlib.reload(pmdm.config)\n",
                "\n",
                "from pmdm.train import train_fold\n",
                "\n",
                "fold_results = {}\n",
                "for fold in range(5):\n",
                "    print(f\"\\n{'='*50}\")\n",
                "    print(f\"  TRAINING FOLD {fold} / 5\")\n",
                "    print(f\"{'='*50}\")\n",
                "    res = train_fold(\n",
                "        fold=fold,\n",
                "        epochs=40,\n",
                "        backbone=\"convnext_tiny\",\n",
                "        batch=8,\n",
                "        num_workers=4,\n",
                "        eval_every=5,\n",
                "        device=\"cuda\",\n",
                "    )\n",
                "    fold_results[fold] = res\n",
                "    print(f\"Fold {fold} finished: {res}\")\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Step 7: Evaluate Out-Of-Fold predictions & Global F1 Threshold\n",
                "!PMDM_DATA=/kaggle/working/data/Task1/PackagingMaterialDifferenceMiningDataset PMDM_WORK=/kaggle/working/work PMDM_CKPT=/kaggle/working/checkpoints python /kaggle/working/scripts/score_all_images.py\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Step 8: Train Candidate Scorer & Evaluate Branches\n",
                "!PMDM_DATA=/kaggle/working/data/Task1/PackagingMaterialDifferenceMiningDataset PMDM_WORK=/kaggle/working/work PMDM_CKPT=/kaggle/working/checkpoints python /kaggle/working/scripts/train_scorer.py\n",
                "!PMDM_DATA=/kaggle/working/data/Task1/PackagingMaterialDifferenceMiningDataset PMDM_WORK=/kaggle/working/work PMDM_CKPT=/kaggle/working/checkpoints python /kaggle/working/scripts/evaluate_branches.py\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Step 9: Export verified Model Bundle & Generate Final Test Submission\n",
                "!PMDM_DATA=/kaggle/working/data/Task1/PackagingMaterialDifferenceMiningDataset PMDM_WORK=/kaggle/working/data/work PMDM_CKPT=/kaggle/working/data/checkpoints python /kaggle/working/scripts/export_bundle.py\n",
                "!PMDM_DATA=/kaggle/working/data/Task1/PackagingMaterialDifferenceMiningDataset PMDM_WORK=/kaggle/working/data/work PMDM_CKPT=/kaggle/working/data/checkpoints python /kaggle/working/scripts/generate_submission.py --threshold 0.31 --output /kaggle/working/submission.csv\n",
                "\n",
                "print(\"\\nSUCCESS! Submission file generated:\")\n",
                "!head -n 10 /kaggle/working/submission.csv\n"
            ]
        }
    ],
    "metadata": {
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 2
}

out_file = repo_dir / "kaggle_training_notebook.ipynb"
out_file.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"Standalone Kaggle notebook generated at {out_file}")
