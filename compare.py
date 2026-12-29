"""Train four decoders with identical data and batch schedules."""
from pathlib import Path
import shutil
import sys
from src import train_ar

MODELS = ("transformer", "gru", "lstm", "rnn")

if __name__ == "__main__":
    for name in MODELS:
        dest = Path("runs") / name
        dest.mkdir(parents=True, exist_ok=True)
        for item in ("tokenizer_best.pt", "codes_train.pt", "codes_val.pt"):
            shutil.copyfile(Path("runs/shared") / item, dest / item)
        sys.argv = ["train_ar", "--config", "configs/comparison.yaml",
                    "--set", f"output_dir={dest.as_posix()}", "--set", f"ar.architecture={name}"]
        print(name)
        train_ar.main()
