import os

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from .config import common_parser, load_config, prepare_output
from .data import build_loader
from .models.vq_audio import VQAudioModel
from .utils import count_params, get_device, save_json, set_seed


def main():
    parser = common_parser("Train audio VQ tokenizer")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    out_dir = prepare_output(cfg)
    device = get_device()
    set_seed(cfg.get("seed", 0))

    aud = cfg["audio_tokenizer"]
    model = VQAudioModel(
        codebook_size=aud["codebook_size"],
        emb_dim=aud["emb_dim"],
        base_channels=aud["base_channels"],
        commitment=aud["commitment"],
    ).to(device)
    print(f"Audio VQ params: {count_params(model)/1e6:.2f}M on {device}")

    opt = optim.AdamW(model.parameters(), lr=aud["lr"])
    loader = build_loader(cfg, "train", shuffle=True)
    metrics = {"train_loss": []}

    for epoch in range(aud["epochs"]):
        model.train()
        total, n = 0.0, 0
        pbar = tqdm(loader, desc=f"AudioVQ ep{epoch+1}")
        for batch in pbar:
            wav = batch["audio_waveform"].to(device)
            recon, vq_loss, _ = model(wav)
            recon_loss = nn.MSELoss()(recon, wav)
            loss = recon_loss + vq_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), aud["grad_clip"])
            opt.step()
            total += loss.item()
            n += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        avg = total / max(n, 1)
        metrics["train_loss"].append(avg)
        print(f"Epoch {epoch+1}: loss={avg:.4f}")

    torch.save({"model": model.state_dict()}, os.path.join(out_dir, "vq_audio_best.pt"))
    save_json(metrics, os.path.join(out_dir, "vq_audio_metrics.json"))
    print("Saved audio tokenizer checkpoint")


if __name__ == "__main__":
    main()
