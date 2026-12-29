"""Build report-grade figures and tables for the MiniVideoPoet report.

All numbers come from recorded run outputs in outputs/<config>/ and the real
clip folder. Runs on CPU only (CUDA disabled before torch import).
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import json
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import load_config, prepare_output
from src.inference import Pipeline
from src.data import build_loader
from src.utils import count_params, to_unit

ROOT = "outputs"
REAL = os.path.join(ROOT, "multimodal_real")
SMOKE = os.path.join(ROOT, "multimodal_smoke")
OUT = os.path.join(ROOT, "report_figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.size": 11, "axes.grid": True, "grid.alpha": 0.25,
    "figure.dpi": 150, "savefig.dpi": 150, "axes.titleweight": "bold",
})
COL = {"video": "#1f77b4", "audio": "#2ca02c", "ar": "#9467bd",
       "sr": "#8c564b", "val": "#ff7f0e", "smoke": "#7f7f7f", "real": "#1f77b4"}


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


real_ar = load(os.path.join(REAL, "ar_metrics.json"))
real_sr = load(os.path.join(REAL, "superres_metrics.json"))
real_audio = load(os.path.join(REAL, "vq_audio_metrics.json"))
real_vid = load(os.path.join(REAL, "vq_video_metrics.json"))
real_eval = load(os.path.join(REAL, "eval_results.json"))
smoke_eval = load(os.path.join(SMOKE, "eval_results.json"))

# Figure R1: 20-epoch training loss, 4 stages
fig, axes = plt.subplots(2, 2, figsize=(10, 7))
ax = axes[0, 0]
ep = range(1, len(real_vid["train_loss"]) + 1)
ax.plot(ep, real_vid["train_loss"], "o-", color=COL["video"], label="train")
ax.plot(ep, real_vid["val_loss"], "o-", color=COL["val"], label="val")
ax.set_title("Video VQ tokenizer"); ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.legend()

ax = axes[0, 1]
ax.plot(ep, real_audio["train_loss"], "o-", color=COL["audio"])
ax.set_title("Audio VQ tokenizer"); ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")

ax = axes[1, 0]
ax.plot(ep, real_ar["train_loss"], "o-", color=COL["ar"])
ax.set_title("Multimodal AR transformer"); ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")

ax = axes[1, 1]
ax.plot(ep, real_sr["train_loss"], "o-", color=COL["sr"])
ax.set_title("Token super-resolution head"); ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")

fig.tight_layout()
fig.savefig(os.path.join(OUT, "Fig_R1_training_loss.png"))
plt.close(fig)
print("saved Fig_R1_training_loss.png")

# Figure R2: video VQ train vs validation
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(ep, real_vid["train_loss"], "o-", color=COL["video"], label="Train loss")
ax.plot(ep, real_vid["val_loss"], "o-", color=COL["val"], label="Validation loss")
ax.set_title("Video VQ tokenizer: training vs validation")
ax.set_xlabel("Epoch"); ax.set_ylabel("Reconstruction + VQ loss"); ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "Fig_R2_video_vq_train_val.png"))
plt.close(fig)
print("saved Fig_R2_video_vq_train_val.png")

# Figure R3: reconstruction metrics smoke vs real
fig, ax = plt.subplots(figsize=(7, 4.5))
labels = ["PSNR (dB)", "SSIM"]
sm = [smoke_eval["tokenizer"]["psnr"], smoke_eval["tokenizer"]["ssim"]]
re = [real_eval["tokenizer"]["psnr"], real_eval["tokenizer"]["ssim"]]
x = np.arange(len(labels)); w = 0.35
b1 = ax.bar(x - w/2, sm, w, color=COL["smoke"], label=f"Smoke (n={smoke_eval['tokenizer']['clips']})")
b2 = ax.bar(x + w/2, re, w, color=COL["real"], label=f"Real clips (n={real_eval['tokenizer']['clips']})")
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 21)
ax.set_title("Tokenizer reconstruction quality")
for b, v in list(zip(b1, sm)) + list(zip(b2, re)):
    ax.text(b.get_x()+b.get_width()/2, v + 0.4, f"{v:.2f}", ha="center", fontweight="bold")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "Fig_R3_reconstruction_metrics.png"))
plt.close(fig)
print("saved Fig_R3_reconstruction_metrics.png")

# Figure R4: caption categories
cats = {"Rabbit / forest": 0, "Jellyfish / underwater": 0,
        "Steampunk / machine": 0, "Traveler / mountain": 0, "Everyday / generic": 0}
for f in glob.glob("data/real_clips/clip_*/caption.txt"):
    t = open(f, encoding="utf-8").read().lower()
    if "jellyfish" in t:
        cats["Jellyfish / underwater"] += 1
    elif "rabbit" in t:
        cats["Rabbit / forest"] += 1
    elif "machine" in t or "mechanical" in t or "steampunk" in t or "gear" in t:
        cats["Steampunk / machine"] += 1
    elif "traveler" in t or "rider" in t or "mountain" in t or "highland" in t or "valley" in t or "trail" in t:
        cats["Traveler / mountain"] += 1
    else:
        cats["Everyday / generic"] += 1

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(list(cats.keys()), list(cats.values()), color="#4c78a8")
ax.set_title("Real-clip caption categories")
ax.set_ylabel("Number of clips"); ax.tick_params(axis="x", rotation=20)
for i, v in enumerate(cats.values()):
    ax.text(i, v + 0.1, str(v), ha="center", fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "Fig_R4_dataset_categories.png"))
plt.close(fig)
print("saved Fig_R4_dataset_categories.png", cats)

# Figure R5: real checkpoint reconstruction grid (CPU)
cfg = load_config("configs/multimodal_real.yaml", [])
out = prepare_output(cfg)
pipe = Pipeline(cfg, out)
print("recon device:", pipe.device)
loader = build_loader(cfg, "val", shuffle=False)
batch = next(iter(loader))
vid = batch["video"][:1]
tokens = pipe.vv.encode(vid)
recon = pipe.vv.decode(tokens, pipe.latent_shape)
vid_n = to_unit(vid).detach().numpy()
rec_n = to_unit(recon).detach().numpy()
T = vid.shape[2]
sel = [0, T//2, T-1]
fig, ax = plt.subplots(2, len(sel), figsize=(9, 5))
for j, t in enumerate(sel):
    o = np.clip(vid_n[0, :, t].transpose(1, 2, 0), 0, 1)
    r = np.clip(rec_n[0, :, t].transpose(1, 2, 0), 0, 1)
    ax[0, j].imshow(o); ax[0, j].set_title(f"original t={t}"); ax[0, j].axis("off")
    ax[1, j].imshow(r); ax[1, j].set_title(f"recon t={t}"); ax[1, j].axis("off")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "Fig_R5_reconstruction_real.png"))
plt.close(fig)
print("saved Fig_R5_reconstruction_real.png")

# Tables
def last(x): return x[-1]
def first(x): return x[0]

params = {"Video VQ tokenizer": count_params(pipe.vv),
          "Audio VQ tokenizer": count_params(pipe.va),
          "AR transformer": count_params(pipe.model),
          "Super-resolution head": count_params(pipe.superres)}
total = sum(params.values())

tasks = [
    ("uncond", "Unconditional generation", "None"),
    ("t2v", "Text-to-video", "Caption (T5-small)"),
    ("i2v", "Image-to-video", "First-frame visual prefix"),
    ("future", "Future frame prediction", "Visual prefix (2 frames)"),
    ("inpaint", "Video inpainting", "Visual prefix (2 frames)"),
    ("outpaint", "Video outpainting", "Visual prefix (2 frames)"),
    ("stylize", "Stylization", "Caption + visual prefix"),
    ("a2v", "Audio-to-video", "Audio prefix"),
    ("v2a", "Video-to-audio", "Visual prefix"),
    ("av_continue", "Audio-video continuation", "Visual + audio prefix"),
]

md = []
md.append("# MiniVideoPoet - Report Tables (generated from recorded run outputs)\n")
md.append("## Table 1. Dataset split (real clips)\n")
md.append("| Split | Clips | Frames/clip | Frame size | Audio | Caption |")
md.append("|---|---|---|---|---|---|")
md.append("| Train | 18 | 12 | 48x48 | 16 kHz mono, 1.0 s | 1 caption |")
md.append("| Validation | 6 | 12 | 48x48 | 16 kHz mono, 1.0 s | 1 caption |")
md.append("| **Total** | **24** | 12 | 48x48 | 16 kHz mono | caption each |\n")

md.append("## Table 2. Model components and parameters\n")
md.append("| Component | Role | Parameters |")
md.append("|---|---|---|")
role = {"Video VQ tokenizer": "Frame-wise 2D encoder/decoder + VQ codebook",
        "Audio VQ tokenizer": "1D encoder/decoder + VQ codebook",
        "AR transformer": "Decoder-only multimodal autoregressive model",
        "Super-resolution head": "Token-space upsampler"}
for k, v in params.items():
    md.append(f"| {k} | {role[k]} | {v:,} |")
md.append(f"| **Total** |  | **{total:,} ({total/1e6:.2f}M)** |\n")

md.append("## Table 3. Tokenizer reconstruction quality\n")
md.append("| Run | Val clips | PSNR (dB) | SSIM |")
md.append("|---|---|---|---|")
md.append(f"| Smoke (synthetic) | {smoke_eval['tokenizer']['clips']} | {smoke_eval['tokenizer']['psnr']:.2f} | {smoke_eval['tokenizer']['ssim']:.3f} |")
md.append(f"| Real clips | {real_eval['tokenizer']['clips']} | {real_eval['tokenizer']['psnr']:.2f} | {real_eval['tokenizer']['ssim']:.3f} |\n")

md.append("## Table 4. Training summary (real-clip run, 20 epochs)\n")
md.append("| Stage | Start train loss | Final train loss | Final val loss |")
md.append("|---|---|---|---|")
md.append(f"| Video VQ tokenizer | {first(real_vid['train_loss']):.4f} | {last(real_vid['train_loss']):.4f} | {last(real_vid['val_loss']):.4f} |")
md.append(f"| Audio VQ tokenizer | {first(real_audio['train_loss']):.4f} | {last(real_audio['train_loss']):.4f} | - |")
md.append(f"| AR transformer | {first(real_ar['train_loss']):.4f} | {last(real_ar['train_loss']):.4f} | - |")
md.append(f"| Super-resolution head | {first(real_sr['train_loss']):.4f} | {last(real_sr['train_loss']):.4f} | - |\n")

md.append("## Table 5. Supported multimodal AR tasks\n")
md.append("| Task ID | Task | Conditioning |")
md.append("|---|---|---|")
for t, name, cond in tasks:
    md.append(f"| `{t}` | {name} | {cond} |")
md.append("")

with open(os.path.join(OUT, "report_tables.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(md))
print("saved report_tables.md")
print("DONE")
