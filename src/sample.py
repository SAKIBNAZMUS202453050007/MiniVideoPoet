"""Draw samples from the trained model for every task it was trained on."""
import os

import torch

from .config import common_parser, load_config, prepare_output
from .inference import Pipeline
from .utils import get_device, save_token_grid, save_video_gif


def main():
    parser = common_parser("Generate samples")
    parser.add_argument("--mode", default="all", choices=["all", "uncond", "i2v", "future", "t2v"])
    parser.add_argument("--num", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    out_dir = prepare_output(cfg)
    device = get_device()
    temperature = args.temperature if args.temperature is not None else cfg["ar"]["temperature"]
    top_k = args.top_k if args.top_k is not None else cfg["ar"]["top_k"]

    pipe = Pipeline(cfg, out_dir, device)
    cache = torch.load(os.path.join(out_dir, "codes_val.pt"), map_location="cpu")
    val_codes = cache["tokens"].long()
    val_captions = cache["captions"]
    samples_dir = os.path.join(out_dir, "samples")
    os.makedirs(samples_dir, exist_ok=True)
    print(
        f"frames={pipe.n_frames} tokens/frame={pipe.tokens_per_frame} "
        f"tokens/clip={pipe.tokens_per_clip} temperature={temperature} top_k={top_k}"
    )

    modes = ["uncond", "i2v", "future", "t2v"] if args.mode == "all" else [args.mode]

    if "uncond" in modes:
        codes = pipe.generate("uncond", num_samples=args.num, temperature=temperature, top_k=top_k, seed=args.seed)
        video = pipe.decode_codes(codes)
        save_video_gif(video, os.path.join(samples_dir, "uncond.gif"), fps=8, cols=2)
        save_token_grid(codes[0], os.path.join(samples_dir, "uncond_tokens.png"), pipe.tokens_per_frame,
                        "unconditioned sample")
        print("uncond ->", os.path.join(samples_dir, "uncond.gif"))

    if "i2v" in modes:
        ground_truth = val_codes[: args.num]
        prefix = ground_truth[:, : pipe.tokens_per_frame]
        codes = pipe.generate("i2v", prefix_codes=prefix, temperature=temperature, top_k=top_k, seed=args.seed)
        generated = pipe.decode_codes(codes)
        real = pipe.decode_codes(ground_truth)
        save_video_gif(torch.cat([real, generated], dim=0), os.path.join(samples_dir, "i2v.gif"), fps=8, cols=args.num)
        print("i2v ->", os.path.join(samples_dir, "i2v.gif"), "(top row real, bottom row generated)")

    if "future" in modes:
        prefix_frames = max(1, pipe.n_frames // 4)
        ground_truth = val_codes[: args.num]
        prefix = ground_truth[:, : prefix_frames * pipe.tokens_per_frame]
        codes = pipe.generate("future", prefix_codes=prefix, temperature=temperature, top_k=top_k, seed=args.seed)
        generated = pipe.decode_codes(codes)
        real = pipe.decode_codes(ground_truth)
        save_video_gif(torch.cat([real, generated], dim=0), os.path.join(samples_dir, "future.gif"), fps=8, cols=args.num)
        print(f"future -> {os.path.join(samples_dir, 'future.gif')} (first {prefix_frames} frames given)")

    if "t2v" in modes:
        captions = val_captions[: args.num]
        codes = pipe.generate("t2v", captions=captions, num_samples=len(captions),
                              temperature=temperature, top_k=top_k, seed=args.seed)
        video = pipe.decode_codes(codes)
        save_video_gif(video, os.path.join(samples_dir, "t2v.gif"), fps=8, cols=2)
        print("t2v ->", os.path.join(samples_dir, "t2v.gif"), "| prompts:", captions)


if __name__ == "__main__":
    main()
