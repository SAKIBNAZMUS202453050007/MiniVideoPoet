import os

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from .config import common_parser, load_config, prepare_output
from .data import build_loader
from .models.vq_video import VQVideoModel
from .utils import count_params, get_device, save_json, set_seed


def main():
    parser = common_parser("Train video VQ tokenizer")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    out_dir = prepare_output(cfg)
    device = get_device()
    set_seed(cfg.get("seed", 0))

    tok = cfg["tokenizer"]
    model = VQVideoModel(
        codebook_size=tok["codebook_size"],
        emb_dim=tok["emb_dim"],
        base_channels=tok["base_channels"],
        commitment=tok["commitment"],
    ).to(device)
    print(f"Video VQ params: {count_params(model)/1e6:.2f}M on {device}")

    opt = optim.AdamW(model.parameters(), lr=tok["lr"], weight_decay=0.0)
    loader = build_loader(cfg, "train", shuffle=True)
    val_loader = build_loader(cfg, "val", shuffle=False)
    metrics = {"train_loss": [], "val_loss": []}
    best_val = float("inf")

    def val_loss():
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                vid = batch["video"].to(device)
                B, C, T, H, W = vid.shape
                frames = vid.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
                recon, _, _ = model(frames)
                tot += nn.MSELoss()(recon, frames).item()
                n += 1
        return tot / max(n, 1)

    for epoch in range(tok["epochs"]):
        model.train()
        total, n = 0.0, 0
        pbar = tqdm(loader, desc=f"VideoVQ ep{epoch+1}")
        for batch in pbar:
            vid = batch["video"].to(device)
            B, C, T, H, W = vid.shape
            frames = vid.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
            recon, vq_loss, _ = model(frames)
            recon_loss = nn.MSELoss()(recon, frames)
            loss = recon_loss + vq_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tok["grad_clip"])
            opt.step()
            total += loss.item()
            n += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        avg = total / max(n, 1)
        vloss = val_loss()
        metrics["train_loss"].append(avg)
        metrics["val_loss"].append(vloss)
        print(f"Epoch {epoch+1}: loss={avg:.4f} val={vloss:.4f}")
        if vloss < best_val:
            best_val = vloss
            torch.save({"model": model.state_dict(), "latent_shape": [4, 16]},
                       os.path.join(out_dir, "vq_video_best.pt"))

    save_json(metrics, os.path.join(out_dir, "vq_video_metrics.json"))
    print("Saved video tokenizer checkpoint")


if __name__ == "__main__":
    main()
