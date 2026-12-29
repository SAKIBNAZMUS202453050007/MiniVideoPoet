"""Encode every clip into visual codes once, so AR training never touches raw video."""
import os

import torch
from tqdm import tqdm

from .config import common_parser, load_config, prepare_output
from .data import build_loader
from .models.vq import VQVAE3D
from .utils import get_device, set_seed


def main():
    args = common_parser("Cache visual codes for the AR stage").parse_args()
    cfg = load_config(args.config, args.overrides)
    set_seed(cfg.get("seed", 0))
    out_dir = prepare_output(cfg)
    device = get_device()

    checkpoint = torch.load(os.path.join(out_dir, "tokenizer_best.pt"), map_location=device)
    tok_cfg = cfg["tokenizer"]
    model = VQVAE3D(
        codebook_size=tok_cfg["codebook_size"],
        emb_dim=tok_cfg["emb_dim"],
        base_channels=tok_cfg["base_channels"],
        commitment=tok_cfg["commitment"],
        ema_decay=tok_cfg["ema_decay"],
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    latent_shape = checkpoint["latent_shape"]
    tokens_per_frame = latent_shape[1] * latent_shape[2]
    print(f"latent_shape={latent_shape} tokens_per_frame={tokens_per_frame}")

    for split in ("train", "val"):
        loader = build_loader(cfg, split, shuffle=False)
        codes, captions = [], []
        for batch in tqdm(loader, desc=f"encode {split}"):
            video = batch["video"].to(device)
            codes.append(model.encode(video).to(torch.int32).cpu())
            captions.extend(batch["caption"])
        tokens = torch.cat(codes, dim=0)
        path = os.path.join(out_dir, f"codes_{split}.pt")
        torch.save(
            {
                "tokens": tokens,
                "captions": captions,
                "latent_shape": latent_shape,
                "tokens_per_frame": tokens_per_frame,
            },
            path,
        )
        print(f"{split}: {tokens.shape} -> {path}")


if __name__ == "__main__":
    main()
