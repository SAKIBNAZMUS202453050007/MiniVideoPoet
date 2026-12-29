"""Train the decoder-only Transformer on cached visual codes."""
import os

import torch
import torch.nn.functional as F
from tqdm import tqdm

from .config import common_parser, load_config, prepare_output
from .models.ar import TASKS, TaskBatcher, TokenLayout, VideoPoetAR
from .text_encoder import TextEncoder
from .utils import AverageMeter, count_params, get_device, save_json, set_seed


def pick_task(probs: dict, use_text: bool, rng: torch.Generator) -> str:
    allowed = {k: v for k, v in probs.items() if k in TASKS and (use_text or k != "t2v")}
    names = list(allowed)
    weights = torch.tensor([allowed[n] for n in names], dtype=torch.float, device=rng.device)
    index = torch.multinomial(weights, 1, generator=rng).item()
    return names[index]


def main():
    args = common_parser("Train the autoregressive video model").parse_args()
    cfg = load_config(args.config, args.overrides)
    set_seed(cfg.get("seed", 0))
    out_dir = prepare_output(cfg)
    device = get_device()
    ar_cfg = cfg["ar"]

    cache = torch.load(os.path.join(out_dir, "codes_train.pt"), map_location="cpu")
    tokens = cache["tokens"].long()
    captions = cache["captions"]
    tokens_per_frame = int(cache["tokens_per_frame"])
    latent_shape = tuple(cache["latent_shape"])
    tokens_per_clip = int(tokens.shape[1])
    n_frames = int(latent_shape[0])

    layout = TokenLayout(int(cfg["tokenizer"]["codebook_size"]))
    use_text = bool(ar_cfg.get("text_conditioning", False))
    text_encoder = TextEncoder(ar_cfg.get("text_model", ""), device) if use_text else None
    text_dim = text_encoder.dim if text_encoder is not None else ar_cfg.get("text_dim", 384)
    if use_text:
        print(f"text encoder: {text_encoder.kind} (dim={text_dim})")

    model = VideoPoetAR(
        broadcast_text=ar_cfg.get("broadcast_text", False),
        architecture=ar_cfg.get("architecture","transformer"),
        vocab_size=layout.vocab_size,
        d_model=ar_cfg["d_model"],
        n_layers=ar_cfg["n_layers"],
        n_heads=ar_cfg["n_heads"],
        max_len=ar_cfg["max_len"],
        dropout=ar_cfg["dropout"],
        text_dim=text_dim,
        text_token_id=layout.text,
    ).to(device)
    print(
        f"device={device} params={count_params(model)/1e6:.2f}M "
        f"tokens_per_frame={tokens_per_frame} tokens_per_clip={tokens_per_clip} frames={n_frames}"
    )

    batcher = TaskBatcher(layout, tokens_per_frame, tokens_per_clip, use_text)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=ar_cfg["lr"], weight_decay=ar_cfg.get("weight_decay", 0.0)
    )
    rng = torch.Generator().manual_seed(int(cfg.get("seed", 0)))
    max_prefix_frames = max(1, n_frames // 2)
    batch_size = int(ar_cfg["batch_size"])

    history = []
    for epoch in range(ar_cfg["epochs"]):
        model.train()
        loss_meter, acc_meter = AverageMeter(), AverageMeter()
        progress = tqdm(range(ar_cfg["steps_per_epoch"]), desc=f"ar ep{epoch+1}")
        for step in progress:
            task = pick_task(ar_cfg["task_probs"], use_text, rng)
            index = torch.randint(0, tokens.shape[0], (batch_size,), generator=rng)
            codes = tokens[index].clone()
            prefix_frames = 1
            if task == "future":
                prefix_frames = int(torch.randint(1, max_prefix_frames + 1, (1,), generator=rng).item())
            text_vectors = None
            if use_text and task == "t2v":
                text_vectors = text_encoder.encode([captions[i] for i in index.tolist()])

            batch = batcher.make(codes, task, text_vectors, prefix_frames)
            input_ids = batch["input_ids"].to(device)
            target_mask = batch["target_mask"].to(device)

            logits = model(input_ids, text=batch["text"])
            shift_logits = logits[:, :-1]
            shift_ids = input_ids[:, 1:]
            shift_mask = target_mask[:, 1:]
            loss = F.cross_entropy(shift_logits[shift_mask], shift_ids[shift_mask])

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), ar_cfg["grad_clip"])
            optimizer.step()

            with torch.no_grad():
                correct = (shift_logits[shift_mask].argmax(-1) == shift_ids[shift_mask]).float().mean()
            loss_meter.update(loss.item(), batch_size)
            acc_meter.update(correct.item(), batch_size)
            if step % ar_cfg["log_every"] == 0:
                progress.set_postfix(
                    task=task, loss=f"{loss_meter.avg:.3f}", ppl=f"{torch.exp(torch.tensor(loss_meter.avg)):.1f}", acc=f"{acc_meter.avg*100:.1f}%"
                )

        record = {
            "epoch": epoch + 1,
            "loss": loss_meter.avg,
            "perplexity": float(torch.exp(torch.tensor(loss_meter.avg))),
            "token_accuracy": acc_meter.avg,
        }
        history.append(record)
        print(record)
        save_json(history, os.path.join(out_dir, "ar_metrics.json"))
        torch.save(
            {
                "model": model.state_dict(),
                "config": cfg,
                "latent_shape": latent_shape,
                "tokens_per_frame": tokens_per_frame,
                "tokens_per_clip": tokens_per_clip,
                "text_kind": text_encoder.kind if use_text else "none",
                "text_dim": text_dim,
            },
            os.path.join(out_dir, "ar_last.pt"),
        )


if __name__ == "__main__":
    main()
