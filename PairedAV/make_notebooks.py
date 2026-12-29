"""Generate Colab and Kaggle Jupyter notebooks for MiniVideoPoet.

Run once locally:  python make_notebooks.py
Produces:  notebooks/colab_video_poet.ipynb, notebooks/kaggle_video_poet.ipynb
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


def build_cells(platform):
    cells = [
        md_cell([
            "# Mini VideoPoet — ", platform, " GPU runner\n",
            "End-to-end multimodal video/audio generation pipeline (VideoPoet-style proof of concept).\n",
            "Enable a GPU first: **Runtime → Change runtime type → GPU** (Colab) or the Kaggle GPU setting.",
        ]),
        code_cell([
            "import os, subprocess, sys\n",
            "print('Python:', sys.version)\n",
            "print('CUDA available check...')\n",
        ]),
    ]

    if platform == "Colab":
        cells += [
            code_cell([
                "# Upload the source zip (MiniVideoPoet source) to Colab Files, then unzip it here.\n",
                "# Alternatively set REPO_URL below if you pushed the code to a Git repo.\n",
                "import os, zipfile, subprocess\n",
                "REPO_URL = ''  # e.g. 'https://github.com/your-org/MiniVideoPoet.git' (optional)\n",
                "if REPO_URL and not os.path.isdir('MiniVideoPoet'):\n",
                "    subprocess.check_call(['git', 'clone', REPO_URL])\n",
                "    %cd MiniVideoPoet\n",
                "else:\n",
                "    uploaded = [f for f in os.listdir('.') if f.endswith('.zip')]\n",
                "    print('Uploaded zips:', uploaded)\n",
                "    assert uploaded, 'Upload the MiniVideoPoet source zip to Colab Files first.'\n",
                "    with zipfile.ZipFile(uploaded[0]) as z:\n",
                "        z.extractall('MiniVideoPoet')\n",
                "    %cd MiniVideoPoet\n",
            ]),
        ]
    else:
        cells += [
            code_cell([
                "# Locate the MiniVideoPoet source mounted from your Kaggle dataset.\n",
                "import glob as _glob\n",
                "candidates = _glob.glob('/kaggle/input/**/src/config.py', recursive=True)\n",
                "assert candidates, 'MiniVideoPoet dataset not found under /kaggle/input.'\n",
                "BASE = os.path.dirname(os.path.dirname(candidates[0]))\n",
                "os.chdir(BASE)\n",
                "print('Source root:', BASE)\n",
            ]),
        ]

    cells += [
        code_cell([
            "!pip install -q -r requirements.txt\n",
            "import torch\n",
            "print('torch', torch.__version__, 'cuda=', torch.cuda.is_available())\n",
        ]),
        md_cell([
            "## Pick a config\n",
            "- `configs/multimodal_smoke.yaml` — tiny CPU-safe check\n",
            "- `configs/multimodal_base.yaml`  — full synthetic run on GPU\n",
            "- `configs/multimodal_real.yaml`  — real paired clips in `data/real_clips`\n",
        ]),
        code_cell([
            "CONFIG = 'configs/multimodal_gpu.yaml'   # T4-safe tuned config; switch to base/real if VRAM allows\n",
        ]),
        code_cell([
            "# Stage 1: video VQ tokenizer\n",
            "!python -m src.train_tokenizer --config {CONFIG}\n",
        ]),
        code_cell([
            "# Stage 2: audio VQ tokenizer\n",
            "!python -m src.train_audio_vq --config {CONFIG}\n",
        ]),
        code_cell([
            "# Stage 3: cache discrete train/val tokens\n",
            "!python -m src.tokenize_dataset --config {CONFIG}\n",
        ]),
        code_cell([
            "# Stage 4: multimodal AR transformer\n",
            "!python -m src.train_ar --config {CONFIG}\n",
        ]),
        code_cell([
            "# Stage 5: token super-resolution head\n",
            "!python -m src.train_superres --config {CONFIG}\n",
        ]),
        code_cell([
            "# Stage 6: evaluate tokenizer reconstruction (PSNR / SSIM)\n",
            "!python -m src.evaluate --config {CONFIG} --num 32\n",
        ]),
        code_cell([
            "# Stage 7: sample all tasks -> GIF + WAV under outputs/<config>/samples/\n",
            "!python -m src.sample --config {CONFIG} --num 1\n",
        ]),
        code_cell([
            "# Launch the Gradio demo (optional; exposes a local URL).\n",
            "# !python -m src.demo --config {CONFIG} --port 7860\n",
        ]),
        md_cell([
            "## Download outputs\n",
            "Checkpoints, metrics and generated media are under `outputs/`. ",
            "Zip and download them from the file panel, or with the cell below.\n",
        ]),
        code_cell([
            "import shutil, glob\n",
            "out_dir = glob.glob('/kaggle/working/outputs/*')[0] if os.path.isdir('/kaggle/working') else glob.glob('/content/outputs/*')[0]\n",
            "shutil.make_archive('/content/minivideopoet_outputs', 'zip', out_dir)\n",
            "print('Created minivideopoet_outputs.zip')\n",
        ]),
    ]
    return cells


def notebook(platform):
    return {
        "cells": build_cells(platform),
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


for platform, fname in [("Colab", "colab_video_poet.ipynb"), ("Kaggle", "kaggle_video_poet.ipynb")]:
    with open(os.path.join(NB_DIR, fname), "w", encoding="utf-8") as f:
        json.dump(notebook(platform), f, indent=2)
    print("wrote", fname)
