import os

import torch
from tqdm import tqdm

from .config import common_parser, load_config, prepare_output
from .data import build_loader
from .models.vq_audio import VQAudioModel
from .models.vq_video import VQVideoModel
from .utils import get_device, set_seed


def main():
    parser = common_parser("Cache discrete visual + audio tokens")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    out_dir = prepare_output(cfg)
    device = get_device()
    set_seed(cfg.get("seed", 0))

    tok = cfg["tokenizer"]
    aud = cfg["audio_tokenizer"]

    vv = VQVideoModel(
        codebook_size=tok["codebook_size"],
        emb_dim=tok["emb_dim"],
        base_channels=tok["base_channels"],
        commitment=tok["commitment"],
    ).to(device)
    va = VQAudioModel(
        codebook_size=aud["codebook_size"],
        emb_dim=aud["emb_dim"],
        base_channels=aud["base_channels"],
        commitment=aud["commitment"],
    ).to(device)

    vv_ckpt = torch.load(os.path.join(out_dir, "vq_video_best.pt"), map_location=device)
    va_ckpt = torch.load(os.path.join(out_dir, "vq_audio_best.pt"), map_location=device)
    vv.load_state_dict(vv_ckpt["model"])
    va.load_state_dict(va_ckpt["model"])
    vv.eval()
    va.eval()
    latent_shape = tuple(vv_ckpt.get("latent_shape", [4, 16]))

    for split in ("train", "val"):
        loader = build_loader(cfg, split, shuffle=False)
        vis_list, aud_list, captions = [], [], []
        with torch.no_grad():
            for batch in tqdm(loader, desc=f"encode {split}"):
                vid = batch["video"].to(device)
                wav = batch["audio_waveform"].to(device)
                vis = vv.encode(vid).flatten(1).cpu()
                a = va.encode(wav).cpu()
                vis_list.append(vis)
                aud_list.append(a)
                captions.extend(batch["caption"])
        vis_all = torch.cat(vis_list, dim=0)
        aud_all = torch.cat(aud_list, dim=0)
        torch.save(
            {
                "vis_tokens": vis_all,
                "aud_tokens": aud_all,
                "captions": captions,
                "latent_shape": list(latent_shape),
            },
            os.path.join(out_dir, f"codes_{split}.pt"),
        )
        print(f"{split}: vis={vis_all.shape} aud={aud_all.shape}")


if __name__ == "__main__":
    main()
