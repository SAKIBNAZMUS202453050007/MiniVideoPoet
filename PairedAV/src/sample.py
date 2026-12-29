import os

import torch

from .config import common_parser, load_config, prepare_output
from .data import build_loader
from .inference import Pipeline
from .utils import set_seed


def main():
    parser = common_parser("Sample generated tokens for all tasks")
    parser.add_argument("--num", type=int, default=1)
    parser.add_argument("--superres", action="store_true", help="enable token super-resolution")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    if args.superres:
        cfg.setdefault("superres", {})["enable"] = True
    out_dir = prepare_output(cfg)
    set_seed(cfg.get("seed", 0))
    pipe = Pipeline(cfg, out_dir)

    tasks = ["uncond", "t2v", "i2v", "future", "inpaint", "outpaint",
             "stylize", "a2v", "v2a", "av_continue"]
    sample_dir = os.path.join(out_dir, "samples")
    os.makedirs(sample_dir, exist_ok=True)

    # Grab one real clip to use as conditioning prefix for image/audio-conditioned
    # tasks. Falls back to an empty prefix if the loader is empty.
    loader = build_loader(cfg, "val", shuffle=False)
    prefix_batch = next(iter(loader), None)
    vis_pref = aud_pref = None
    prefix_caption = "a short animated clip with gentle motion"
    vis_per_frame = int(cfg.get("ar", {}).get("vis_per_frame", 144))
    if prefix_batch is not None:
        vv = pipe.vv
        vid = prefix_batch["video"][:1].to(pipe.device)
        aud = prefix_batch["audio_waveform"][:1].to(pipe.device)
        prefix_caption = prefix_batch["caption"][0] or prefix_caption
        with torch.no_grad():
            vis_pref = vv.encode(vid).flatten(1)
            aud_pref = pipe.va.encode(aud)
    for task in tasks:
        caption = prefix_caption if task in ("t2v", "stylize") else None
        vp = ap = None
        prefix_len = 0
        prefix_vis_frames = 0
        if vis_pref is not None and task in ("i2v", "future", "inpaint", "outpaint", "stylize"):
            vp = vis_pref[:, :vis_per_frame]
            prefix_len = vp.shape[1]
            prefix_vis_frames = 1 if task == "i2v" else 2
        if aud_pref is not None and task in ("a2v", "av_continue"):
            ap = aud_pref[:, : vis_per_frame]
            prefix_len = ap.shape[1]
        if vis_pref is not None and task == "av_continue":
            vp = vis_pref[:, :vis_per_frame]
            prefix_len = vp.shape[1] + ap.shape[1]
            prefix_vis_frames = 1
        tokens = pipe.generate(
            task, num_samples=args.num,
            temperature=cfg["ar"]["temperature"], top_k=cfg["ar"]["top_k"],
            caption=caption, vis_prefix=vp, aud_prefix=ap,
        )
        gif, wav = pipe.decode_to_media(tokens, task, os.path.join(sample_dir, task),
                                        prefix_len=prefix_len,
                                        prefix_vis_frames=prefix_vis_frames)
        print(f"[{task}] tokens shape={tuple(tokens.shape)} gif={gif} wav={wav}")

    # Extra text-to-video comparison: a contrasting caption, same seed, to show
    # that the generated sequence follows the text prompt rather than a fixed clip.
    alt_caption = "A jellyfish drifts slowly through calm blue underwater water, soft trailing tentacles."
    tokens = pipe.generate(
        "t2v", num_samples=args.num,
        temperature=cfg["ar"]["temperature"], top_k=cfg["ar"]["top_k"],
        caption=alt_caption,
    )
    gif, wav = pipe.decode_to_media(tokens, "t2v", os.path.join(sample_dir, "t2v_alt"),
                                    prefix_len=0, prefix_vis_frames=0)
    print(f"[t2v_alt] caption={alt_caption!r} gif={gif} wav={wav}")


if __name__ == "__main__":
    main()
