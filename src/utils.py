"""Shared helpers: seeding, metrics, visualisation, run logging."""
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def to_unit(x: torch.Tensor) -> torch.Tensor:
    """Map a [-1, 1] tensor into [0, 1]."""
    return (x.clamp(-1.0, 1.0) + 1.0) / 2.0


class AverageMeter:
    def __init__(self):
        self.total = 0.0
        self.count = 0

    def update(self, value, n=1):
        self.total += float(value) * n
        self.count += n

    @property
    def avg(self):
        return self.total / max(self.count, 1)

    def reset(self):
        self.total = 0.0
        self.count = 0


def psnr(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> float:
    """PSNR for tensors already in [0, 1]."""
    mse = F.mse_loss(pred.float(), target.float())
    return float(10.0 * torch.log10(1.0 / (mse + eps)))


def _gaussian_window(size: int = 11, sigma: float = 1.5, device=None, dtype=None):
    coords = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window = (g[:, None] @ g[None, :])[None, None]
    return window.to(device=device, dtype=dtype)


def _ssim_2d(pred, target, window, c1=0.01 ** 2, c2=0.03 ** 2):
    channels = pred.shape[1]
    window = window.expand(channels, 1, -1, -1)
    pad = window.shape[-1] // 2
    mu_x = F.conv2d(pred, window, padding=pad, groups=channels)
    mu_y = F.conv2d(target, window, padding=pad, groups=channels)
    sigma_x = F.conv2d(pred * pred, window, padding=pad, groups=channels) - mu_x ** 2
    sigma_y = F.conv2d(target * target, window, padding=pad, groups=channels) - mu_y ** 2
    sigma_xy = F.conv2d(pred * target, window, padding=pad, groups=channels) - mu_x * mu_y
    numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2)
    return (numerator / denominator).mean()


def ssim(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Mean SSIM; accepts (B, C, H, W) or (B, C, T, H, W) in [0, 1]."""
    pred = pred.float()
    target = target.float()
    if pred.dim() == 5:
        b, c, t, h, w = pred.shape
        pred = pred.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        target = target.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    window = _gaussian_window(device=pred.device, dtype=pred.dtype)
    return float(_ssim_2d(pred, target, window))


def _to_pil(frame: torch.Tensor):
    from PIL import Image

    array = (to_unit(frame.detach().cpu()) * 255).round().byte().numpy()
    if array.shape[0] == 1:
        array = np.repeat(array, 3, axis=0)
    return Image.fromarray(np.transpose(array, (1, 2, 0)))


def save_video_gif(videos: torch.Tensor, path: str, fps: int = 8, cols: int = 4) -> None:
    """videos: (N, 3, T, H, W) in [-1, 1]. Grid of clips animated as one GIF."""
    from PIL import Image

    videos = videos.detach().cpu()
    n, _, t, h, w = videos.shape
    cols = min(cols, n)
    rows = (n + cols - 1) // cols
    frames = []
    for step in range(t):
        canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
        for i in range(n):
            r, c = divmod(i, cols)
            frame = _to_pil(videos[i, :, step])
            canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = np.asarray(frame)
        frames.append(canvas)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    images = [Image.fromarray(f) for f in frames]
    images[0].save(
        path, save_all=True, append_images=images[1:], duration=int(1000 / fps), loop=0
    )


def save_token_grid(tokens: torch.Tensor, path: str, tokens_per_frame: int, title: str = ""):
    """Draw the visual token stream as a monochrome image (token id -> brightness)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tokens = tokens.detach().cpu().long()
    tpf = tokens_per_frame
    frames = tokens.numel() // tpf
    grid = tokens[: frames * tpf].reshape(frames, tpf)
    grid = grid.float() / max(int(tokens.max().item()), 1)
    fig, ax = plt.subplots(figsize=(6, max(1.2, 0.35 * frames)))
    ax.imshow(grid.numpy(), aspect="auto", cmap="viridis", interpolation="nearest")
    ax.set_xlabel("token position within frame")
    ax.set_ylabel("frame")
    ax.set_title(title or "visual token stream")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_json(path: str, default=None):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
