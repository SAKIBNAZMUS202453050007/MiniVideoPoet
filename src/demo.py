"""Gradio demo: same model, one page per task."""
import os

import torch

from .config import common_parser, load_config, prepare_output
from .inference import Pipeline
from .utils import get_device, save_token_grid, save_video_gif


def build_demo(cfg, out_dir, device):
    import gradio as gr

    pipe = Pipeline(cfg, out_dir, device)
    cache = torch.load(os.path.join(out_dir, "codes_val.pt"), map_location="cpu")
    val_codes = cache["tokens"].long()
    val_captions = cache["captions"]
    sample_dir = os.path.join(out_dir, "demo")
    os.makedirs(sample_dir, exist_ok=True)

    def frame_to_codes(image) -> torch.Tensor:
        from PIL import Image
        import numpy as np

        if image is None:
            return val_codes[:1, : pipe.tokens_per_frame]
        array = np.asarray(Image.fromarray(image).convert("RGB").resize(
            (cfg["data"]["frame_size"], cfg["data"]["frame_size"])
        )).astype("float32") / 255.0
        frame = torch.from_numpy(array).permute(2, 0, 1)[None, :, None]  # (1,3,1,H,W)
        clip = frame.repeat(1, 1, cfg["data"]["seq_len"], 1, 1) * 2.0 - 1.0
        return pipe.encode_video(clip)[:, : pipe.tokens_per_frame]

    def run(task, caption, image, num_samples, temperature, top_k):
        num_samples = int(num_samples)
        if task == "i2v":
            codes = pipe.generate(
                "i2v",
                prefix_codes=frame_to_codes(image),
                temperature=temperature,
                top_k=int(top_k),
                seed=None,
            )
        elif task == "future":
            prefix_frames = max(1, pipe.n_frames // 4)
            prefix = val_codes[:num_samples, : prefix_frames * pipe.tokens_per_frame]
            codes = pipe.generate(
                "future", prefix_codes=prefix, temperature=temperature, top_k=int(top_k)
            )
        elif task == "t2v":
            if pipe.text_encoder is None:
                raise gr.Error("this model was trained without text conditioning")
            codes = pipe.generate(
                "t2v",
                captions=[caption or "a digit moving"],
                num_samples=num_samples,
                temperature=temperature,
                top_k=int(top_k),
            )
        else:
            codes = pipe.generate(
                "uncond", num_samples=num_samples, temperature=temperature, top_k=int(top_k)
            )

        video = pipe.decode_codes(codes)
        gif_path = os.path.join(sample_dir, f"sample_{task}.gif")
        save_video_gif(video, gif_path, fps=8, cols=2)
        token_path = os.path.join(sample_dir, f"tokens_{task}.png")
        save_token_grid(codes[0], token_path, pipe.tokens_per_frame, f"{task} token stream")

        unique = len(torch.unique(codes).tolist())
        stats = (
            f"task={task} frames={pipe.n_frames} tokens/clip={pipe.tokens_per_clip} "
            f"unique codes={unique}/{pipe.codebook_size}"
        )
        return gif_path, token_path, stats

    with gr.Blocks(title="Mini-VideoPoet") as demo:
        gr.Markdown(
            "## Mini-VideoPoet\n"
            "Reduced-scale reproduction of *VideoPoet*: clips are tokenised, then a "
            "decoder-only Transformer predicts the next visual token."
        )
        with gr.Row():
            with gr.Column():
                task = gr.Radio(
                    ["uncond", "i2v", "future", "t2v"], value="i2v", label="task"
                )
                caption = gr.Textbox(
                    value=val_captions[0] if val_captions else "a digit moving",
                    label="text prompt (t2v only)",
                )
                image = gr.Image(label="first frame (i2v; leave empty for a dataset sample)")
                num_samples = gr.Slider(1, 4, value=2, step=1, label="samples")
                temperature = gr.Slider(0.3, 1.5, value=1.0, step=0.05, label="temperature")
                top_k = gr.Slider(1, 256, value=64, step=1, label="top-k")
                button = gr.Button("generate", variant="primary")
            with gr.Column():
                gif_out = gr.Image(label="generated clip", type="filepath")
                token_out = gr.Image(label="visual token stream", type="filepath")
                stats_out = gr.Textbox(label="stats")
        button.click(run, [task, caption, image, num_samples, temperature, top_k],
                     [gif_out, token_out, stats_out])
    return demo


def main():
    parser = common_parser("Launch the Gradio demo")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    out_dir = prepare_output(cfg)
    demo = build_demo(cfg, out_dir, get_device())
    demo.launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
