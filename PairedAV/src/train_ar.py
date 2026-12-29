import os

import torch
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

from .config import common_parser, load_config, prepare_output
from .models.ar import TASK_IDS, MultiModalAR
from .text_encoder import TextEncoder
from .utils import count_params, get_device, save_json, set_seed


def main():
    parser = common_parser("Train multimodal AR transformer")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    out_dir = prepare_output(cfg)
    device = get_device()
    set_seed(cfg.get("seed", 0))

    ar_cfg = cfg["ar"]
    cache = torch.load(os.path.join(out_dir, "codes_train.pt"), map_location="cpu")
    vis = cache["vis_tokens"].long()
    aud = cache["aud_tokens"].long()
    captions = cache["captions"]
    n = vis.shape[0]

    use_text = bool(ar_cfg.get("text_conditioning", False))
    text_cpu = bool(ar_cfg.get("text_on_cpu", False))
    text_dev = "cpu" if text_cpu else device
    text_enc = TextEncoder(ar_cfg.get("text_model", ""), device, ar_cfg.get("text_dim", 384),
                            encode_device=text_dev)
    text_dim = text_enc.dim

    model = MultiModalAR(
        vocab_size=cfg["tokenizer"]["codebook_size"],
        d_model=ar_cfg["d_model"],
        n_layers=ar_cfg["n_layers"],
        n_heads=ar_cfg["n_heads"],
        max_len=ar_cfg["max_len"],
        text_dim=text_dim,
    ).to(device)
    print(f"AR params: {count_params(model)/1e6:.2f}M on {device}")

    opt = optim.AdamW(model.parameters(), lr=ar_cfg["lr"], weight_decay=ar_cfg.get("weight_decay", 0.0))
    task_names = list(TASK_IDS.keys())
    metrics = {"train_loss": []}
    batch_size = ar_cfg["batch_size"]

    for epoch in range(ar_cfg["epochs"]):
        model.train()
        total, steps = 0.0, 0
        seq_len_limit = int(ar_cfg.get("seq_len_limit", 256))
    # Per-task prefix sizes (in tokens). i2v sees one visual frame; a2v sees the
    # audio prefix; future/inpaint/outpaint/stylize see a visual prefix; av_continue
    # sees both visual and audio prefixes; uncond/t2v/v2a have no prefix.
        vis_per_frame = int(ar_cfg.get("vis_per_frame", 48))
        prefix_frames = {
            "i2v": 1, "future": 2, "inpaint": 2, "outpaint": 2, "stylize": 2,
        }
        pbar = tqdm(range(ar_cfg["steps_per_epoch"]), desc=f"AR ep{epoch+1}")
        for _ in pbar:
            idx = torch.randint(0, n, (batch_size,))
            v = vis[idx].to(device)
            a = aud[idx].to(device)
            task = task_names[torch.randint(0, len(task_names), (1,)).item()]
            # The autoregressive target sequence is the visual video for every
            # video task; v2a predicts the audio waveform sequence instead.
            seq = a if task == "v2a" else v
            seq = seq[:, :seq_len_limit]
            task_ids = torch.full((batch_size,), TASK_IDS[task], device=device)

            text_vec = None
            if use_text and task in ("t2v", "stylize", "a2v"):
                caps = [captions[i.item()] for i in idx]
                text_vec = text_enc.encode(caps)

            # Build the conditioning prefix tokens for this task. Keep the audio
            # prefix short so it does not eat the whole AR sequence window.
            if task in prefix_frames:
                pf = prefix_frames[task]
                prefix = v[:, : pf * vis_per_frame]
            elif task == "a2v":
                prefix = a[:, :vis_per_frame]
            elif task == "av_continue":
                prefix = torch.cat([v[:, :vis_per_frame], a[:, :vis_per_frame]], dim=1)
            else:
                prefix = seq[:, :0]

            cond_seq = torch.cat([prefix, seq], dim=1)[:, :seq_len_limit]
            inp = cond_seq[:, :-1]
            tgt = cond_seq[:, 1:]
            logits = model(inp, task_ids, text_vec)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), ar_cfg["grad_clip"])
            opt.step()

            total += loss.item()
            steps += 1
            pbar.set_postfix(loss=f"{loss.item():.3f}", task=task)

        avg = total / max(steps, 1)
        metrics["train_loss"].append(avg)
        print(f"Epoch {epoch+1}: loss={avg:.4f} ppl={torch.exp(torch.tensor(avg)):.1f}")

    torch.save(
        {
            "model": model.state_dict(),
            "text_dim": text_dim,
            "text_kind": text_enc.kind,
        },
        os.path.join(out_dir, "ar_best.pt"),
    )
    save_json(metrics, os.path.join(out_dir, "ar_metrics.json"))
    print("Saved AR checkpoint")


if __name__ == "__main__":
    main()
