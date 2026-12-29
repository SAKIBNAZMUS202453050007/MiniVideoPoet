"""Generate the Kaggle Jupyter notebook for MiniVideoPoet.

Run once locally:  python make_notebooks.py
"""
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
NB_DIR = os.path.join(ROOT, "notebooks")
os.makedirs(NB_DIR, exist_ok=True)


def code_cell(source):
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": source,
    }


def md_cell(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source}


KAGGLE_CELLS = [
    md_cell([
        "# Mini VideoPoet — Kaggle GPU Runner\n",
        "End-to-end VideoPoet-style multimodal video/audio generation pipeline.\n",
        "\n",
        "### Setup in Kaggle\n",
        "1. **Add data**: right panel → *Add Input* → upload this project as a Dataset, "
        "or use the provided source zip. The code mounts under `/kaggle/input/...`.\n",
        "2. **GPU**: right panel → *Settings → Accelerator* → choose **GPU T4 x2** (or GPU P100).\n",
        "3. Run cells top to bottom. Outputs are written to `/kaggle/working/`.\n",
    ]),
    code_cell([
        "import os, sys, glob, subprocess, shutil\n",
        "import torch\n",
        "\n",
        "print('Python:', sys.version)\n",
        "print('torch:', torch.__version__)\n",
        "print('CUDA available:', torch.cuda.is_available())\n",
        "if torch.cuda.is_available():\n",
        "    print('GPU:', torch.cuda.get_device_name(0))\n",
    ]),
    code_cell([
        "# Locate the MiniVideoPoet source mounted from your Kaggle dataset.\n",
        "# It searches /kaggle/input for a folder containing src/config.py.\n",
        "candidates = glob.glob('/kaggle/input/**/src/config.py', recursive=True)\n",
        "assert candidates, 'MiniVideoPoet dataset not found under /kaggle/input. Add it as an input.'\n",
        "BASE = os.path.dirname(os.path.dirname(candidates[0]))\n",
        "os.chdir(BASE)\n",
        "print('Source root:', BASE)\n",
        "!ls -la\n",
    ]),
    code_cell([
        "# Install dependencies (Kaggle already has torch/torchvision; this fills the rest).\n",
        "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'])\n",
        "import importlib\n",
        "for m in ['yaml', 'tqdm', 'soundfile', 'gradio', 'transformers', 'PIL']:\n",
        "    importlib.import_module(m)\n",
        "print('Dependencies OK; cuda=', torch.cuda.is_available())\n",
    ]),
    md_cell([
        "## Pick a config\n",
        "- `configs/multimodal_smoke.yaml` — tiny check, runs anywhere\n",
        "- `configs/multimodal_base.yaml`  — full synthetic run on GPU\n",
        "- `configs/multimodal_real.yaml`  — real paired clips in `data/real_clips`\n",
    ]),
    code_cell([
        "CONFIG = 'configs/multimodal_real.yaml'   # real paired clips, T4-safe tuned config\n",
        "OUTPUT = '/kaggle/working/minivideopoet_outputs'\n",
        "os.makedirs(OUTPUT, exist_ok=True)\n",
    ]),
    code_cell([
        "# Run the full pipeline end to end: tokenizer -> audio VQ -> token cache -> AR -> superres -> eval -> sample\n",
        "!python -m src.run_pipeline {CONFIG}\n",
    ]),
    md_cell([
        "## Collect and download outputs\n",
        "Checkpoints, metrics and generated media are copied to `/kaggle/working/` and zipped, "
        "so they appear in the Kaggle *Output* panel after the run.",
    ]),
    code_cell([
        "src_out = glob.glob('/kaggle/working/outputs/*')[0]\n",
        "shutil.copytree(src_out, os.path.join(OUTPUT, os.path.basename(src_out)), dirs_exist_ok=True)\n",
        "archive = shutil.make_archive(OUTPUT, 'zip', OUTPUT)\n",
        "print('Archive:', archive)\n",
        "!ls -la /kaggle/working\n",
    ]),
]

NOTEBOOK = {
    "cells": KAGGLE_CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "kaggle": {"accelerator": "gpu", "dataSources": []},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

with open(os.path.join(NB_DIR, "kaggle_video_poet.ipynb"), "w", encoding="utf-8") as f:
    json.dump(NOTEBOOK, f, indent=2)
print("wrote kaggle_video_poet.ipynb")
