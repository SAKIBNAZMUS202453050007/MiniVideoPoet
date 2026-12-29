import os

import numpy as np
import torch

from .config import common_parser, load_config, prepare_output
from .data import build_loader
from .inference import Pipeline
from .utils import get_device, psnr, save_json, ssim, to_unit


def main():
    parser = common_parser("Evaluate tokenizer reconstruction and sampling")
    parser.add_argument("--num", type=int, default=16)
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    out_dir = prepare_output(cfg)
    device = get_device()
    pipe = Pipeline(cfg, out_dir)

    loader = build_loader(cfg, "val", shuffle=False)
    psnr_sum, ssim_sum, count = 0.0, 0.0, 0
    with torch.no_grad():
        for batch in loader:
            vid = batch["video"].to(device)
            tokens = pipe.vv.encode(vid)
            recon = pipe.vv.decode(tokens, pipe.latent_shape).cpu()
            vid = vid.cpu()
            psnr_sum += psnr(to_unit(recon), to_unit(vid)) * vid.shape[0]
            ssim_sum += ssim(to_unit(recon), to_unit(vid)) * vid.shape[0]
            count += vid.shape[0]
            if count >= args.num:
                break

    results = {
        "tokenizer": {
            "psnr": psnr_sum / max(count, 1),
            "ssim": ssim_sum / max(count, 1),
            "clips": count,
        }
    }
    save_json(results, os.path.join(out_dir, "eval_results.json"))
    print(f"PSNR={results['tokenizer']['psnr']:.2f} SSIM={results['tokenizer']['ssim']:.3f}")


if __name__ == "__main__":
    main()
