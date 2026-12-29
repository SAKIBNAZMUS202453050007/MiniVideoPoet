import importlib
import sys

from .config import load_config


def main():
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else "configs/multimodal_real.yaml"
    load_config(cfg_path)

    stages = [
        "train_tokenizer",
        "train_audio_vq",
        "tokenize_dataset",
        "train_ar",
        "train_superres",
        "evaluate",
        "sample",
    ]
    for stage in stages:
        print(f"=== src.{stage} ===", flush=True)
        sys.argv = ["mini_video_poet", "--config", cfg_path]
        mod = importlib.import_module(f"src.{stage}")
        mod.main()
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
