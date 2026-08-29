"""Generate clean, valid Kaggle Jupyter notebook."""
import json
from pathlib import Path

nb = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Packaging Material Difference Mining — 5-Fold Training Notebook\n",
                "\n",
                "This notebook runs the complete 5-fold training pipeline, out-of-fold evaluation, candidate scorer training, and test submission generation on Kaggle (T4/P100 GPU).\n",
                "\n",
                "## Setup Instructions on Kaggle:\n",
                "1. Accelerators: Enable **GPU T4 x2** or **GPU P100** in notebook settings.\n",
                "2. Internet: Turn **Internet ON** in notebook settings.\n",
                "3. Set your Google Drive link or Kaggle dataset path in Cell 3."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Step 1: Install required dependencies\n",
                "!pip install -q timm opencv-python-headless pandas numpy gdown\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Step 2: Set up environment and paths\n",
                "import os\n",
                "from pathlib import Path\n",
                "\n",
                "os.environ[\"PMDM_DATA\"] = \"/kaggle/working/data\"\n",
                "os.environ[\"PMDM_WORK\"] = \"/kaggle/working/work\"\n",
                "os.environ[\"PMDM_CKPT\"] = \"/kaggle/working/checkpoints\"\n",
                "\n",
                "data_dir = Path(\"/kaggle/working/data\")\n",
                "work_dir = Path(\"/kaggle/working/work\")\n",
                "ckpt_dir = Path(\"/kaggle/working/checkpoints\")\n",
                "\n",
                "for p in [data_dir, work_dir, ckpt_dir]:\n",
                "    p.mkdir(parents=True, exist_ok=True)\n",
                "\n",
                "print(\"Environment initialized:\")\n",
                "print(f\"  PMDM_DATA: {data_dir}\")\n",
                "print(f\"  PMDM_WORK: {work_dir}\")\n",
                "print(f\"  PMDM_CKPT: {ckpt_dir}\")\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Step 3: Download dataset from Google Drive or extract Kaggle dataset\n",
                "# REPLACE YOUR_GOOGLE_DRIVE_LINK_HERE with your actual Google Drive link or file ID!\n",
                "GDRIVE_LINK = \"YOUR_GOOGLE_DRIVE_LINK_HERE\"\n",
                "\n",
                "if \"YOUR_GOOGLE_DRIVE_LINK\" in GDRIVE_LINK:\n",
                "    print(\"NOTE: If you attached the dataset via Kaggle Input Dataset, copy it to /kaggle/working/data.\")\n",
                "    # Example if uploaded as Kaggle Dataset:\n",
                "    # !cp -r /kaggle/input/packaging-material-dataset/* /kaggle/working/data/\n",
                "else:\n",
                "    import gdown\n",
                "    zip_path = \"/kaggle/working/dataset.zip\"\n",
                "    gdown.download(GDRIVE_LINK, zip_path, quiet=False, fuzzy=True)\n",
                "    !unzip -q {zip_path} -d /kaggle/working/data/\n",
                "    print(\"Dataset extracted to /kaggle/working/data/\")\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Step 4: Verify GPU and PyTorch environment\n",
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
                "# Step 5: Locate code directory & run Stage 0 Preprocessing over all 300 image pairs\n",
                "import sys\n",
                "import os\n",
                "from pathlib import Path\n",
                "\n",
                "# Auto-discover src/ directory on Kaggle\n",
                "possible_paths = [\n",
                "    \"/kaggle/working/src\",\n",
                "    \"/kaggle/working/task1-repo/src\",\n",
                "    \"/kaggle/working\",\n",
                "]\n",
                "for root, dirs, _ in os.walk(\"/kaggle\"):\n",
                "    if \"pmdm\" in dirs:\n",
                "        possible_paths.insert(0, str(Path(root)))\n",
                "\n",
                "for p in possible_paths:\n",
                "    if Path(p).exists() and str(p) not in sys.path:\n",
                "        sys.path.insert(0, str(p))\n",
                "\n",
                "from pmdm.preprocess import preprocess_pair\n",
                "from pmdm.config import N_TRAIN, N_TEST\n",
                "\n",
                "print(\"Starting Stage 0 Preprocessing (alignment, blur matching, ink maps)...\")\n",
                "for split, n in [(\"train\", N_TRAIN), (\"test\", N_TEST)]:\n",
                "    for idx in range(n):\n",
                "        info = preprocess_pair(split, idx)\n",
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
                "!python scripts/score_all_images.py\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Step 8: Train Candidate Scorer & Evaluate Branches\n",
                "!python scripts/train_scorer.py\n",
                "!python scripts/evaluate_branches.py\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Step 9: Export verified Model Bundle & Generate Final Test Submission\n",
                "!python scripts/export_bundle.py\n",
                "!python scripts/generate_submission.py --threshold 0.31 --output /kaggle/working/submission.csv\n",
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

repo_dir = Path(__file__).resolve().parents[1]
out_file = repo_dir / "kaggle_training_notebook.ipynb"
out_file.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"Valid Kaggle notebook generated at {out_file}")
