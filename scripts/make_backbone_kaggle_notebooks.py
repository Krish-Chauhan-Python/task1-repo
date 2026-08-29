"""Generate self-contained single-holdout Kaggle notebooks for SwinV2 and DINOv2."""
from __future__ import annotations

import json
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src" / "pmdm"


def code_cell(lines: list[str]) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": [line if line.endswith("\n") else line + "\n" for line in lines]}


def notebook(model_label: str, backbone: str, tile: int, batch: int, accumulation: int) -> dict:
    files = {f"src/pmdm/{p.name}": p.read_text(encoding="utf-8") for p in sorted(SRC.glob("*.py"))}
    writer = [
        "# Write the complete PMDM experiment package into Kaggle working storage",
        "from pathlib import Path",
        "FILES = " + repr(files),
        "for rel, text in FILES.items():",
        "    target = Path('/kaggle/working') / rel",
        "    target.parent.mkdir(parents=True, exist_ok=True)",
        "    target.write_text(text, encoding='utf-8')",
        "print(f'Wrote {len(FILES)} PMDM source files')",
    ]
    discover = [
        "# Discover the attached Kaggle dataset; optionally set GDRIVE_LINK to download an archive.",
        "import os, sys, shutil",
        "from pathlib import Path",
        "GDRIVE_LINK = ''  # optional Google Drive share URL",
        "if GDRIVE_LINK.strip():",
        "    import gdown",
        "    archive = '/kaggle/working/dataset.zip'",
        "    gdown.download(GDRIVE_LINK, archive, fuzzy=True, quiet=False)",
        "    shutil.unpack_archive(archive, '/kaggle/working/data')",
        "markers = list(Path('/kaggle').rglob('train_template_000.png'))",
        "if not markers:",
        "    raise FileNotFoundError('Attach the Task1 dataset or set GDRIVE_LINK; train_template_000.png was not found.')",
        "DATA_ROOT = markers[0].parent.parent.parent",
        "RUN_DIR = Path('/kaggle/working') / '" + model_label.lower() + "_holdout_run'",
        "os.environ.update({'PMDM_DATA': str(DATA_ROOT), 'PMDM_WORK': str(RUN_DIR / 'work'), 'PMDM_CKPT': str(RUN_DIR / 'checkpoints'), 'HF_HOME': str(RUN_DIR / 'hf_cache')})",
        "sys.path.insert(0, '/kaggle/working/src')",
        "RUN_DIR.mkdir(parents=True, exist_ok=True)",
        "print({'dataset': str(DATA_ROOT), 'run_dir': str(RUN_DIR)})",
    ]
    return {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": [
                f"# PMDM {model_label} single-holdout experiment\n",
                "\n",
                "Enable a Kaggle GPU and Internet, attach the Task1 dataset, then Run All. This notebook retains the PMDM preprocessing, synthetic data, CenterNet detector and tiled inference workflow while evaluating one backbone without cross-validation.\n",
            ]},
            code_cell(writer),
            code_cell(["# Kaggle's Torch build requires SymPy 1.13.1; isolate it from Kaggle's preloaded SymPy 1.14.",
                       "# Do not reinstall torch or torchvision: Kaggle's preinstalled CUDA pair must stay matched.",
                       "PMDM_DEPS = '/kaggle/working/pmdm_pydeps'",
                       "%pip install -q --upgrade --target /kaggle/working/pmdm_pydeps --no-deps sympy==1.13.1",
                       "%pip install -q timm==1.0.11 opencv-python-headless pandas numpy gdown"]),
            code_cell(discover),
            code_cell(["# Dependency regression check and GPU preflight.", "import sys",
                       "if PMDM_DEPS not in sys.path: sys.path.insert(0, PMDM_DEPS)",
                       "# A previously failed import can leave the old SymPy module cached in this kernel.",
                       "for name in list(sys.modules):",
                       "    if name == 'sympy' or name.startswith('sympy.'): del sys.modules[name]",
                       "import sympy",
                       "assert sympy.__version__ == '1.13.1', f'Expected SymPy 1.13.1, got {sympy.__version__}'",
                       "import torch, torchvision, timm",
                       "assert torch.cuda.is_available(), 'Enable a Kaggle GPU accelerator before running training.'",
                       "print({'torch': torch.__version__, 'torchvision': torchvision.__version__, 'timm': timm.__version__, 'gpu': torch.cuda.get_device_name(0)})"]),
            code_cell(["# Stage 0: preserve the existing alignment, blur matching, and ink-map preprocessing.",
                       "from pmdm.preprocess import preprocess_pair", "from pmdm.config import N_TRAIN, N_TEST",
                       "for split, count in [('train', N_TRAIN), ('test', N_TEST)]:",
                       "    for idx in range(count):", "        preprocess_pair(split, idx)",
                       "    print(f'Prepared {count} {split} pairs')"]),
            code_cell(["# Generate a compact synthetic set, then write the index consumed by the training loader.",
                       "import json", "from pmdm.synth import generate", "from pmdm.config import SYNTH",
                       "boxes = generate(800, seed=2026)", "synthetic_root = SYNTH / 'synth'",
                       "(synthetic_root / 'boxes.json').write_text(json.dumps(boxes))",
                       "print(f'Generated {len(boxes)} usable synthetic pairs at {synthetic_root}')"]),
            code_cell(["# Train one deterministic 80/20 holdout experiment; this does not run CV folds.",
                       "from pmdm.experiments import train_holdout", "from pmdm.config import CKPT",
                       f"result = train_holdout(backbone='{backbone}', out_dir=CKPT / '" + model_label.lower() + "', epochs=40, ",
                       f"                       batch={batch}, accumulation={accumulation}, tile={tile}, n_synth=600, eval_every=5, seed=2026)",
                       "print(result)"]),
            code_cell(["# Re-evaluate the held-out 40 real pairs and export raw candidates plus an inspection CSV.",
                       "from pmdm.experiments import export_holdout_run", "from pmdm.config import CKPT",
                       f"report = export_holdout_run(checkpoint=CKPT / '" + model_label.lower() + "' / 'best.pt', backbone='" + backbone + "', ",
                       f"                            out_dir=CKPT / '" + model_label.lower() + "', tile={tile}, seed=2026)",
                       "print(json.dumps(report, indent=2))", "print('Download the full run directory:', RUN_DIR)"]),
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python", "version": "3.11"}},
        "nbformat": 4, "nbformat_minor": 5,
    }


def main() -> None:
    specs = [
        ("swinv2", "SwinV2", "swinv2_tiny_window8_256.ms_in1k", 768, 4, 2, "kaggle_swinv2_train.ipynb"),
        ("dinov2", "DINOv2", "vit_small_patch14_dinov2.lvd142m", 700, 1, 8, "kaggle_dinov2_train.ipynb"),
    ]
    for directory, label, backbone, tile, batch, accumulation, filename in specs:
        out = REPO / directory / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(notebook(label, backbone, tile, batch, accumulation), indent=1), encoding="utf-8")
        print(out)


if __name__ == "__main__":
    main()
