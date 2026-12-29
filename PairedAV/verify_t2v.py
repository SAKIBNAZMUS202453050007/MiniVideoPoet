import glob, os
import torch
import imageio.v2 as iio

from src.config import load_config
from src.inference import Pipeline

cfg = load_config("configs/multimodal_real.yaml", [])
out_dir = "outputs/multimodal_real"
pipe = Pipeline(cfg, out_dir)

# 1) Frame counts of saved GIFs
print("=== GIF frame counts ===")
for p in sorted(glob.glob(os.path.join(out_dir, "samples", "*.gif"))):
    r = iio.get_reader(p)
    n = sum(1 for _ in r)
    r.close()
    print(f"  {os.path.basename(p):18s} frames={n}")

# 2) Caption sensitivity: same seed, two contrasting captions
cap_a = "A white animated rabbit hops through a sunny green forest, trees and bright daylight."
cap_b = "A jellyfish drifts slowly through calm blue underwater water, soft trailing tentacles."

torch.manual_seed(12345)
tok_a = pipe.generate("t2v", num_samples=1, caption=cap_a, seed=12345,
                      temperature=cfg["ar"]["temperature"], top_k=cfg["ar"]["top_k"])
torch.manual_seed(12345)
tok_b = pipe.generate("t2v", num_samples=1, caption=cap_b, seed=12345,
                      temperature=cfg["ar"]["temperature"], top_k=cfg["ar"]["top_k"])

a = tok_a[0].tolist()
b = tok_b[0].tolist()
diff = sum(x != y for x, y in zip(a, b))
print(f"\n=== caption sensitivity ===")
print(f"  tokens={len(a)}  differing={diff}  ({100*diff/len(a):.1f}%)")
print(f"  caption A: {cap_a}")
print(f"  caption B: {cap_b}")
