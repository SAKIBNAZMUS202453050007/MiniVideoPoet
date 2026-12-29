import os

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from .config import common_parser, load_config, prepare_output
from .data import build_loader
from .models.superres import TokenSuperRes
from .utils import get_device, save_json


def main():
    parser = common_parser("Train token super-resolution")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    out_dir = prepare_output(cfg)
    device = get_device()

    cache = torch.load(os.path.join(out_dir, "codes_train.pt"), map_location="cpu")
    tokens = cache["vis_tokens"].long().to(device)

    sr = TokenSuperRes(
        codebook_size=cfg["tokenizer"]["codebook_size"],
        emb_dim=cfg["ar"]["d_model"],
        max_len=tokens.shape[1],
    ).to(device)
    opt = optim.AdamW(sr.parameters(), lr=2e-4, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    epochs = cfg.get("superres", {}).get("epochs", 6)
    batch_size = cfg["data"]["batch_size"]
    metrics = {"train_loss": []}

    seq_limit = int(cfg["ar"].get("seq_len_limit", 256))
    for epoch in range(epochs):
        sr.train()
        total, steps = 0.0, 0
        perm = torch.randperm(tokens.shape[0])
        pbar = tqdm(range(0, tokens.shape[0] - batch_size, batch_size), desc=f"SR ep{epoch+1}")
        for start in pbar:
            idx = perm[start:start + batch_size]
            tok = tokens[idx][:, :seq_limit]
            inp, tgt = tok[:, :-1], tok[:, 1:]
            logits = sr(inp)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item()
            steps += 1
            pbar.set_postfix(loss=f"{loss.item():.3f}")
        avg = total / max(steps, 1)
        metrics["train_loss"].append(avg)
        print(f"Epoch {epoch+1}: loss={avg:.4f}")

    torch.save(sr.state_dict(), os.path.join(out_dir, "superres_best.pt"))
    save_json(metrics, os.path.join(out_dir, "superres_metrics.json"))
    print("Saved super-resolution checkpoint")


if __name__ == "__main__":
    main()
