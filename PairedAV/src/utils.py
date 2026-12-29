import json
import os
import random

import numpy as np
import torch


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_unit(x):
    return (x.clamp(-1.0, 1.0) + 1.0) / 2.0


def psnr(a, b, max_val=1.0):
    mse = torch.mean((a - b) ** 2).item()
    if mse <= 1e-12:
        return 100.0
    return float(20.0 * np.log10(max_val / np.sqrt(mse)))


def ssim(a, b):
    # lightweight proxy SSIM (global luminance/contrast)
    mu_a, mu_b = a.mean(), b.mean()
    va, vb = a.var(), b.var()
    cov = ((a - mu_a) * (b - mu_b)).mean()
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float(((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2)))


def count_params(model):
    return sum(p.numel() for p in model.parameters())
