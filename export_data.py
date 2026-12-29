from pathlib import Path
import numpy as np
from src.config import load_config
from src.data import build_dataset, PackedClips

cfg = load_config("configs/comparison.yaml")
Path("clips").mkdir(exist_ok=True)
for split in ("train","val"):
    dataset = build_dataset(cfg,split)
    items = [dataset[i] for i in range(len(dataset))]
    path = Path("clips") / (split + ".npz")
    np.savez_compressed(path, frames=np.stack([x["video"][0].numpy() for x in items]),
                        captions=[x["caption"] for x in items],
                        labels=np.stack([x["labels"].numpy() for x in items]),
                        sources=np.repeat(cfg["data"]["sources"], len(items)//4))
    packed = PackedClips(path)
    assert all(packed[i]["video"].equal(x["video"]) and packed[i]["caption"] == x["caption"]
               for i,x in enumerate(items))
    print(split, len(packed), "verified")
