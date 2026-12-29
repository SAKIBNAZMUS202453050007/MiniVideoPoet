"""CPU-only diagnostic plots for the local smoke run.

Forces CPU before importing torch, reads the freshly trained smoke checkpoints
and metrics, and writes PNGs under outputs/multimodal_smoke/figures/.
"""
import os

# Force CPU before torch loads so CUDA is never touched.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.config import load_config, prepare_output
from src.inference import Pipeline
from src.data import build_loader
from src.utils import to_unit

BASE = "outputs/multimodal_smoke"
FIG = os.path.join(BASE, "figures")
os.makedirs(FIG, exist_ok=True)


def load(name):
    with open(os.path.join(BASE, name), encoding="utf-8") as f:
        return json.load(f)


ar = load("ar_metrics.json")
sr = load("superres_metrics.json")
va = load("vq_audio_metrics.json")
vv = load("vq_video_metrics.json")
ev = load("eval_results.json")

# ---- Figure 1: training loss curves (2x2) ----
fig, axes = plt.subplots(2, 2, figsize=(10, 7))

# Video VQ train + val
ax = axes[0, 0]
ax.plot(range(1, len(vv["train_loss"]) + 1), vv["train_loss"], "o-",
        color="#1f77b4", label="train")
ax.plot(range(1, len(vv["val_loss"]) + 1), vv["val_loss"], "o-",
        color="#ff7f0e", label="val")
ax.set_title("Video VQ tokenizer")
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.grid(alpha=0.3); ax.legend()

# Audio VQ
ax = axes[0, 1]
ax.plot(range(1, len(va["train_loss"]) + 1), va["train_loss"], "o-",
        color="#2ca02c", label="train")
ax.set_title("Audio VQ tokenizer")
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.grid(alpha=0.3); ax.legend()

# AR
ax = axes[1, 0]
ax.plot(range(1, len(ar["train_loss"]) + 1), ar["train_loss"], "o-",
        color="#9467bd", label="train")
ax.set_title("Multimodal AR transformer")
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.grid(alpha=0.3); ax.legend()

# Super-resolution
ax = axes[1, 1]
ax.plot(range(1, len(sr["train_loss"]) + 1), sr["train_loss"], "o-",
        color="#8c564b", label="train")
ax.set_title("Token super-resolution head")
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.grid(alpha=0.3); ax.legend()

fig.tight_layout()
loss_path = os.path.join(FIG, "training_loss_curves.png")
fig.savefig(loss_path, dpi=130)
plt.close(fig)
print("saved", loss_path)

# ---- Figure 2: tokenizer reconstruction (original vs decoded) ----
cfg = load_config("configs/multimodal_smoke.yaml", [])
out = prepare_output(cfg)
pipe = Pipeline(cfg, out)
print("plot device:", pipe.device)

loader = build_loader(cfg, "val", shuffle=False)
batch = next(iter(loader))
vid = batch["video"][:1]
tokens = pipe.vv.encode(vid)
recon = pipe.vv.decode(tokens, pipe.latent_shape)
vid_n = to_unit(vid).detach().numpy()
rec_n = to_unit(recon).detach().numpy()

T = vid.shape[2]
sel = [0, T // 2, T - 1]
fig, ax = plt.subplots(2, len(sel), figsize=(9, 5))
for j, t in enumerate(sel):
    o = np.clip(vid_n[0, :, t].transpose(1, 2, 0), 0, 1)
    r = np.clip(rec_n[0, :, t].transpose(1, 2, 0), 0, 1)
    ax[0, j].imshow(o); ax[0, j].set_title(f"original t={t}"); ax[0, j].axis("off")
    ax[1, j].imshow(r); ax[1, j].set_title(f"recon t={t}"); ax[1, j].axis("off")
fig.tight_layout()
recon_path = os.path.join(FIG, "reconstruction_comparison.png")
fig.savefig(recon_path, dpi=130)
plt.close(fig)
print("saved", recon_path)

# ---- Figure 3: evaluation metrics ----
psnr = ev["tokenizer"]["psnr"]
ssim = ev["tokenizer"]["ssim"]
fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(["PSNR (dB)", "SSIM"], [psnr, ssim], color=["#2ca02c", "#9467bd"])
ax.set_ylim(0, 21)
ax.set_title(f"Tokenizer reconstruction ({ev['tokenizer']['clips']} val clips)")
for b, v in zip(bars, [psnr, ssim]):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.2f}",
            ha="center", fontweight="bold")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
metric_path = os.path.join(FIG, "eval_metrics.png")
fig.savefig(metric_path, dpi=130)
plt.close(fig)
print("saved", metric_path)

print("DONE. cuda_available:", torch.cuda.is_available())
