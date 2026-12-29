import os

import torch

from .config import common_parser, load_config, prepare_output
from .inference import Pipeline
from .utils import set_seed


def build_demo(cfg, out_dir):
    import gradio as gr

    pipe = Pipeline(cfg, out_dir)
    media_dir = os.path.join(out_dir, "demo")
    os.makedirs(media_dir, exist_ok=True)

    def run(task, prompt, temp, topk, use_sr):
        cfg.setdefault("superres", {})["enable"] = use_sr
        tokens = pipe.generate(
            task, num_samples=1, temperature=temp, top_k=topk, caption=prompt or None,
        )
        out_path = os.path.join(media_dir, task)
        gif, wav = pipe.decode_to_media(tokens, task, out_path)
        return f"Generated tokens, shape={tuple(tokens.shape)}", gif, wav

    with gr.Blocks(title="Mini VideoPoet") as demo:
        gr.Markdown("# Mini VideoPoet — Multimodal Demo")
        task = gr.Dropdown(
            choices=["uncond", "t2v", "i2v", "future", "inpaint", "outpaint",
                     "stylize", "a2v", "v2a", "av_continue"],
            value="uncond", label="Task",
        )
        prompt = gr.Textbox(value="a moving blob", label="Text prompt (t2v/stylize)")
        temp = gr.Slider(0.3, 1.5, value=1.0, step=0.05, label="Temperature")
        topk = gr.Slider(1, 128, value=64, step=1, label="Top-K")
        use_sr = gr.Checkbox(label="Enable token super-resolution", value=False)
        status = gr.Textbox(label="Result")
        gif = gr.Image(label="Generated video frames")
        wav = gr.Audio(label="Generated audio")
        btn = gr.Button("Generate")
        btn.click(run, [task, prompt, temp, topk, use_sr], [status, gif, wav])
    return demo


def main():
    parser = common_parser("Launch Gradio demo")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    out_dir = prepare_output(cfg)
    set_seed(cfg.get("seed", 0))
    demo = build_demo(cfg, out_dir)
    demo.launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
