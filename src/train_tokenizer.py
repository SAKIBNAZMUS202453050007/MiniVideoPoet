"""Train the 3D VQ tokenizer."""
import os
import time

import torch
import torch.nn.functional as F
from tqdm import tqdm

from .config import common_parser, load_config, prepare_output
from .data import build_loader
from .models.vq import VQVAE3D, infer_latent_shape
from .utils import (
    AverageMeter,
    count_params,
    get_device,
    psnr,
    save_json,
    save_video_gif,
    set_seed,
    ssim,
    to_unit,
)


def evaluate(model, loader, device, max_batches: int = 8):
    model.eval()
    l1 = AverageMeter()
    quality = AverageMeter()
    structural = AverageMeter()
    with torch.no_grad():
        for step, batch in enumerate(loader):
            if step >= max_batches:
                break
            video = batch["video"].to(device)
            recon, _ = model(video)
            l1.update(F.l1_loss(recon, video).item(), video.shape[0])
            frames_pred, frames_true = to_unit(recon), to_unit(video)
            quality.update(psnr(frames_pred, frames_true), video.shape[0])
            structural.update(ssim(frames_pred, frames_true), video.shape[0])
    return {"val_l1": l1.avg, "val_psnr": quality.avg, "val_ssim": structural.avg}


def main():
    args = common_parser("Train the 3D VQ tokenizer").parse_args()
    cfg = load_config(args.config, args.overrides)
    set_seed(cfg.get("seed", 0))
    out_dir = prepare_output(cfg)
    device = get_device()

    tok_cfg = cfg["tokenizer"]
    model = VQVAE3D(
        codebook_size=tok_cfg["codebook_size"],
        emb_dim=tok_cfg["emb_dim"],
        base_channels=tok_cfg["base_channels"],
        commitment=tok_cfg["commitment"],
        ema_decay=tok_cfg["ema_decay"],
    ).to(device)

    latent_shape = infer_latent_shape(model, cfg["data"]["seq_len"], cfg["data"]["frame_size"], device)
    tokens_per_clip = latent_shape[0] * latent_shape[1] * latent_shape[2]
    print(f"device={device} params={count_params(model)/1e6:.2f}M")
    print(f"latent_shape={latent_shape} tokens_per_clip={tokens_per_clip}")

    loader = build_loader(cfg, "train")
    val_loader = build_loader(cfg, "val", shuffle=False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=tok_cfg["lr"], weight_decay=tok_cfg.get("weight_decay", 0.0)
    )

    history = []
    best = float("inf")
    for epoch in range(tok_cfg["epochs"]):
        model.train()
        recon_meter, commit_meter, ppl_meter = AverageMeter(), AverageMeter(), AverageMeter()
        progress = tqdm(loader, total=tok_cfg["steps_per_epoch"], desc=f"tokenizer ep{epoch+1}")
        for step, batch in enumerate(progress):
            if step >= tok_cfg["steps_per_epoch"]:
                break
            video = batch["video"].to(device)
            recon, quantized = model(video)
            recon_loss = F.l1_loss(recon, video)
            loss = recon_loss + tok_cfg.get("mse_weight", 0) * F.mse_loss(recon, video) + tok_cfg["commitment"] * quantized["commitment_loss"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tok_cfg["grad_clip"])
            optimizer.step()

            recon_meter.update(recon_loss.item(), video.shape[0])
            commit_meter.update(quantized["commitment_loss"].item(), video.shape[0])
            ppl_meter.update(quantized["perplexity"].item(), video.shape[0])
            if step % tok_cfg["log_every"] == 0:
                util = (quantized["usage"] > 0).float().mean().item()
                progress.set_postfix(
                    l1=f"{recon_meter.avg:.4f}",
                    commit=f"{commit_meter.avg:.4f}",
                    ppl=f"{ppl_meter.avg:.0f}",
                    used=f"{util*100:.0f}%",
                )

        metrics = evaluate(model, val_loader, device)
        metrics.update(
            {
                "epoch": epoch + 1,
                "train_l1": recon_meter.avg,
                "perplexity": ppl_meter.avg,
            }
        )
        history.append(metrics)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()})
        save_json(history, os.path.join(out_dir, "tokenizer_metrics.json"))

        checkpoint = {
            "model": model.state_dict(),
            "config": cfg,
            "latent_shape": latent_shape,
            "tokens_per_clip": tokens_per_clip,
            "epoch": epoch + 1,
            "val_l1": metrics["val_l1"],
        }
        torch.save(checkpoint, os.path.join(out_dir, "tokenizer_last.pt"))
        if metrics["val_l1"] < best:
            best = metrics["val_l1"]
            torch.save(checkpoint, os.path.join(out_dir, "tokenizer_best.pt"))

        with torch.no_grad():
            sample = next(iter(val_loader))["video"][:4].to(device)
            recon, _ = model(sample)
            grid = torch.cat([sample, recon], dim=0)
            save_video_gif(grid, os.path.join(out_dir, f"recon_ep{epoch+1}.gif"), fps=8, cols=4)

    print(f"done in {time.strftime('%H:%M:%S')} | best val_l1={best:.4f}")


if __name__ == "__main__":
    main()
