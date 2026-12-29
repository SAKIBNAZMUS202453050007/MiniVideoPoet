"""Quantitative evaluation.

Reports, honestly labelled:
  * tokenizer reconstruction quality (PSNR / SSIM)
  * image-to-video and future-prediction quality against a copy-last-frame baseline
  * per-frame error growth over the clip (autoregressive drift)
  * FD-f, a frame-level Frechet distance over ResNet-18 features. This is a proxy
    for the paper's I3D-based FVD, not the same metric.
  * token repetition, the "repetitive decoding" failure mode VideoPoet reports
"""
import os

import numpy as np
import torch

from .config import common_parser, load_config, prepare_output
from .data import build_loader
from .inference import Pipeline
from .utils import get_device, psnr, save_json, ssim, to_unit


def _sqrtm_psd(matrix: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(matrix)
    values = np.clip(values, 0.0, None)
    return (vectors * np.sqrt(values)) @ vectors.T


def frechet_distance(features_a: np.ndarray, features_b: np.ndarray) -> float:
    mean_a, mean_b = features_a.mean(0), features_b.mean(0)
    cov_a = np.cov(features_a, rowvar=False)
    cov_b = np.cov(features_b, rowvar=False)
    root_a = _sqrtm_psd(cov_a)
    inner = root_a @ cov_b @ root_a
    covmean_trace = np.trace(_sqrtm_psd(inner))
    return float(
        ((mean_a - mean_b) ** 2).sum() + np.trace(cov_a) + np.trace(cov_b) - 2 * covmean_trace
    )


def build_feature_extractor(device):
    import torch.nn as nn

    try:
        from torchvision.models import ResNet18_Weights, resnet18

        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        note = "resnet18 (ImageNet pretrained)"
    except Exception:
        from torchvision.models import resnet18

        model = resnet18(weights=None)
        note = "resnet18 (random weights, weak proxy)"
    model.fc = nn.Identity()
    return model.eval().to(device), note


@torch.no_grad()
def frame_features(model, videos: torch.Tensor, device, chunk: int = 64) -> np.ndarray:
    """videos: (B,3,T,H,W) in [-1,1] -> (B*T, 512) features."""
    frames = videos.permute(0, 2, 1, 3, 4).reshape(-1, *videos.shape[-3:])
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    outputs = []
    for start in range(0, frames.shape[0], chunk):
        piece = to_unit(frames[start:start + chunk].to(device))
        piece = torch.nn.functional.interpolate(piece, size=(112, 112), mode="area")
        piece = (piece - mean) / std
        outputs.append(model(piece).flatten(1).cpu().numpy())
    return np.concatenate(outputs, axis=0)


def repetition_rate(codes: torch.Tensor, n: int = 4) -> dict:
    """Fraction of repeated n-grams; high values indicate decoding collapse."""
    total, repeated = 0, 0
    for row in codes:
        grams = [tuple(row[i:i + n].tolist()) for i in range(len(row) - n + 1)]
        total += len(grams)
        repeated += len(grams) - len(set(grams))
    unique_share = len(torch.unique(codes).tolist()) / max(int(codes.max().item()) + 1, 1)
    return {
        "repeated_ngram_fraction": repeated / max(total, 1),
        "unique_codes_used": unique_share,
    }


def per_frame_scores(pred: torch.Tensor, target: torch.Tensor) -> list:
    pred, target = to_unit(pred), to_unit(target)
    scores = []
    for t in range(pred.shape[2]):
        scores.append(psnr(pred[:, :, t], target[:, :, t]))
    return scores


def main():
    parser = common_parser("Evaluate the mini VideoPoet pipeline")
    parser.add_argument("--num", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top_k", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    out_dir = prepare_output(cfg)
    device = get_device()
    temperature = args.temperature if args.temperature is not None else cfg["ar"]["temperature"]
    top_k = args.top_k if args.top_k is not None else cfg["ar"]["top_k"]
    os.makedirs(os.path.join(out_dir, "figures"), exist_ok=True)

    pipe = Pipeline(cfg, out_dir, device)
    val_codes = torch.load(os.path.join(out_dir, "codes_val.pt"), map_location="cpu")["tokens"].long()
    num = min(args.num, val_codes.shape[0])
    real_codes = val_codes[:num]
    real_video = pipe.decode_codes(real_codes).cpu()

    results = {}

    # ---- tokenizer reconstruction on raw clips -------------------------------
    val_loader = build_loader(cfg, "val", shuffle=False)
    recon_psnr, recon_ssim, count = 0.0, 0.0, 0
    with torch.no_grad():
        for batch in val_loader:
            video = batch["video"].to(device)
            recon = pipe.decode_codes(pipe.encode_video(video)).cpu()
            recon_psnr += psnr(to_unit(recon), to_unit(video.cpu())) * video.shape[0]
            recon_ssim += ssim(to_unit(recon), to_unit(video.cpu())) * video.shape[0]
            count += video.shape[0]
    results["tokenizer"] = {
        "psnr": recon_psnr / max(count, 1),
        "ssim": recon_ssim / max(count, 1),
        "clips": count,
    }
    print("tokenizer:", {k: round(v, 3) if isinstance(v, float) else v for k, v in results["tokenizer"].items()})

    # ---- image-to-video and future prediction -------------------------------
    def score_task(task: str, prefix_frames: int):
        prefix = real_codes[:, : prefix_frames * pipe.tokens_per_frame]
        codes = pipe.generate(task, prefix_codes=prefix, temperature=temperature, top_k=top_k, seed=0)
        video = pipe.decode_codes(codes).cpu()
        baseline = real_video[:, :, :1].repeat(1, 1, real_video.shape[2], 1, 1)
        scores = {
            "model_psnr": psnr(to_unit(video), to_unit(real_video)),
            "model_ssim": ssim(to_unit(video), to_unit(real_video)),
            "baseline_psnr": psnr(to_unit(baseline), to_unit(real_video)),
            "baseline_ssim": ssim(to_unit(baseline), to_unit(real_video)),
            "prefix_frames": prefix_frames,
        }
        scores.update(repetition_rate(codes))
        scores["per_frame_psnr_model"] = per_frame_scores(video, real_video)
        scores["per_frame_psnr_baseline"] = per_frame_scores(baseline, real_video)
        return scores, video, codes

    i2v_scores, i2v_video, i2v_codes = score_task("i2v", 1)
    results["image_to_video"] = {k: v for k, v in i2v_scores.items() if not k.startswith("per_frame")}
    print("i2v:", {k: round(v, 3) if isinstance(v, float) else v for k, v in results["image_to_video"].items()})

    future_frames = max(1, pipe.n_frames // 4)
    future_scores, _, _ = score_task("future", future_frames)
    results["future_prediction"] = {k: v for k, v in future_scores.items() if not k.startswith("per_frame")}
    print("future:", {k: round(v, 3) if isinstance(v, float) else v for k, v in results["future_prediction"].items()})

    # ---- unconditioned + distribution-level comparison ----------------------
    uncond_codes = pipe.generate("uncond", num_samples=min(num, 32), temperature=temperature, top_k=top_k, seed=0)
    uncond_video = pipe.decode_codes(uncond_codes).cpu()
    results["uncond_sampling"] = repetition_rate(uncond_codes)

    extractor, extractor_note = build_feature_extractor(device)
    real_features = frame_features(extractor, real_video.to(device), device)
    i2v_features = frame_features(extractor, i2v_video.to(device), device)
    uncond_features = frame_features(extractor, uncond_video.to(device), device)
    results["fd_f"] = {
        "feature_extractor": extractor_note,
        "i2v_minus_real": frechet_distance(i2v_features, real_features),
        "uncond_minus_real": frechet_distance(uncond_features, real_features),
        "i2v_minus_uncond": frechet_distance(i2v_features, uncond_features),
        "note": "frame-level Frechet distance; proxy for the paper's I3D-based FVD",
    }
    print("FD-f:", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in results["fd_f"].items()})

    # ---- codebook usage -----------------------------------------------------
    with torch.no_grad():
        usage = torch.bincount(val_codes.flatten(), minlength=pipe.codebook_size).float()
    usage = usage / usage.sum()
    results["codebook"] = {
        "size": pipe.codebook_size,
        "codes_used_fraction": float((usage > 0).float().mean()),
        "top_code_share": float(usage.max()),
    }

    save_json(results, os.path.join(out_dir, "eval_results.json"))
    _plots(results, i2v_scores, usage, out_dir)
    print("saved ->", os.path.join(out_dir, "eval_results.json"))


def _plots(results, i2v_scores, usage, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = os.path.join(out_dir, "figures")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    names = ["PSNR (dB)", "SSIM"]
    model_values = [results["image_to_video"]["model_psnr"], results["image_to_video"]["model_ssim"]]
    base_values = [results["image_to_video"]["baseline_psnr"], results["image_to_video"]["baseline_ssim"]]
    for ax, name, model_value, base_value in zip(axes, names, model_values, base_values):
        ax.bar(["copy frame 1", "model"], [base_value, model_value], color=["#9aa5b1", "#2f6feb"])
        ax.set_title(name)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Image-to-video: model vs trivial baseline")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "i2v_vs_baseline.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(i2v_scores["per_frame_psnr_model"], marker="o", label="model")
    ax.plot(i2v_scores["per_frame_psnr_baseline"], marker="s", linestyle="--", label="copy frame 1")
    ax.set_xlabel("frame index")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("Error accumulates over the generated clip")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "per_frame_psnr.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.bar(range(len(usage)), usage.numpy(), width=1.0)
    ax.set_xlabel("code index")
    ax.set_ylabel("share of tokens")
    ax.set_title(f"Codebook usage ({results['codebook']['codes_used_fraction']*100:.0f}% of codes used)")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "codebook_usage.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
