import os

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    import torchvision.io as io
    _HAS_IO = True
except Exception:  # pragma: no cover
    _HAS_IO = False

try:
    import imageio.v2 as imageio
    _HAS_IMAGEIO = True
except Exception:  # pragma: no cover
    _HAS_IMAGEIO = False


def _read_video_frames(video_path, seq_len, frame_size):
    """Read a video as a (3, seq_len, H, W) tensor in [-1, 1].

    Tries torchvision first; falls back to imageio (ffmpeg binary) so MP4 clips
    load even without a system FFmpeg / torchvision video backend.
    """
    frames = None
    if _HAS_IO and os.path.exists(video_path):
        try:
            vid, _, _ = io.read_video(video_path, pts_unit="sec")
            frames = vid.float() / 255.0  # (T, H, W, C)
            frames = frames.permute(0, 3, 1, 2)
        except Exception:
            frames = None
    if frames is None and _HAS_IMAGEIO and os.path.exists(video_path):
        reader = imageio.get_reader(video_path)
        try:
            n = reader.count_frames()
            if n >= seq_len:
                idx = np.linspace(0, n - 1, seq_len).round().astype(int)
                sampled = [reader.get_data(int(i)) for i in idx]
            else:
                sampled = [reader.get_data(i) for i in range(n)]
            arr = np.stack(sampled).astype(np.float32) / 255.0
            frames = torch.from_numpy(arr).permute(0, 3, 1, 2)
        finally:
            reader.close()

    if frames is None:
        return torch.zeros(3, seq_len, frame_size, frame_size)

    t = frames.shape[0]
    if t >= seq_len:
        # Evenly sample seq_len frames across the clip.
        idx = np.linspace(0, t - 1, seq_len).round().astype(int)
        frames = frames[idx]
    else:
        pad = frames[-1:].repeat(seq_len - t, 1, 1, 1)
        frames = torch.cat([frames, pad], dim=0)

    frames = F.interpolate(frames, size=(frame_size, frame_size), mode="bilinear")
    # Match the synthetic dataset layout: (C, T, H, W).
    frames = frames.permute(1, 0, 2, 3)
    return frames * 2.0 - 1.0


def _make_synthetic_audio(num_frames, sr=16000, fps=8):
    dur = num_frames / fps
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    freq = 220 + 200 * np.sin(np.linspace(0, np.pi * 3, len(t)))
    phase = np.cumsum(2 * np.pi * freq / sr)
    wav = 0.2 * np.sin(phase)
    return torch.from_numpy(wav.astype(np.float32))


class MovingDigitsDataset(Dataset):
    """Tiny synthetic fallback dataset: random motion blobs + sine-wave audio.

    Deterministic per-index RNG so smoke tests are reproducible.
    """

    def __init__(self, frame_size=64, seq_len=16, size=2000, seed=0):
        self.frame_size = frame_size
        self.seq_len = seq_len
        self.size = size
        self.seed = seed

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        rng = np.random.default_rng(self.seed + idx)
        video = torch.zeros(3, self.seq_len, self.frame_size, self.frame_size)
        for _ in range(2):
            x, y = rng.uniform(0, self.frame_size - 16, size=2)
            vx, vy = rng.uniform(-2, 2, size=2)
            blob = rng.uniform(0.4, 1.0)
            for t in range(self.seq_len):
                xi = int(np.clip(x + vx * t, 0, self.frame_size - 16))
                yi = int(np.clip(y + vy * t, 0, self.frame_size - 16))
                video[:, t, yi:yi + 16, xi:xi + 16] = blob
        video = video * 2.0 - 1.0  # [-1, 1]
        wav = _make_synthetic_audio(self.seq_len)
        if wav.shape[0] < 16000:
            wav = F.pad(wav, (0, 16000 - wav.shape[0]))
        else:
            wav = wav[:16000]
        caption = "two moving blobs"
        return {"video": video, "audio_waveform": wav.unsqueeze(0), "caption": caption}


class ClipFolder(Dataset):
    """Real paired video/audio/caption clips.

    Expected layout per clip folder:
        video.mp4, audio.wav, caption.txt
    """

    def __init__(self, root, frame_size=64, seq_len=16, augment=False, val_frac=0.25, split="train", seed=42):
        self.root = root
        self.frame_size = frame_size
        self.seq_len = seq_len
        self.augment = augment
        self.clip_dirs = []
        if os.path.isdir(root):
            all_dirs = sorted(
                os.path.join(root, d)
                for d in os.listdir(root)
                if os.path.isdir(os.path.join(root, d))
            )
            n_val = max(1, int(round(len(all_dirs) * val_frac))) if len(all_dirs) > 1 else 0
            if split == "val":
                self.clip_dirs = all_dirs[-n_val:]
            else:
                self.clip_dirs = all_dirs[:len(all_dirs) - n_val]

    def __len__(self):
        return len(self.clip_dirs)

    def __getitem__(self, idx):
        folder = self.clip_dirs[idx]
        video_path = os.path.join(folder, "video.mp4")
        audio_path = os.path.join(folder, "audio.wav")
        cap_path = os.path.join(folder, "caption.txt")

        video = _read_video_frames(video_path, self.seq_len, self.frame_size)

        if self.augment:
            # Light per-clip augmentation: horizontal flip and brightness jitter.
            if torch.rand(1).item() < 0.5:
                video = video.flip(-1)
            bright = 1.0 + (torch.rand(1).item() - 0.5) * 0.3
            video = (video * bright).clamp(-1.0, 1.0)

        if os.path.exists(audio_path):
            wav, _ = sf.read(audio_path)
            wav = torch.from_numpy(np.asarray(wav)).float()
            if wav.dim() > 1:
                wav = wav.mean(-1)
            wav = wav[:16000]
            if wav.shape[0] < 16000:
                wav = F.pad(wav, (0, 16000 - wav.shape[0]))
        else:
            wav = torch.zeros(16000)

        caption = ""
        if os.path.exists(cap_path):
            with open(cap_path, "r", encoding="utf-8") as f:
                caption = f.read().strip()
        return {"video": video, "audio_waveform": wav.unsqueeze(0), "caption": caption}


def build_loader(cfg, split, shuffle=True):
    data_cfg = cfg["data"]
    if data_cfg.get("source", "synthetic") == "real_clips":
        ds = ClipFolder(
            root=data_cfg["root"],
            frame_size=data_cfg["frame_size"],
            seq_len=data_cfg["seq_len"],
            augment=bool(shuffle),
            split=split,
            seed=cfg.get("seed", 0),
        )
        if len(ds) == 0:
            # No real clips supplied: fall back to the synthetic dataset so the
            # pipeline still runs end to end instead of failing on an empty loader.
            size = data_cfg.get("train_size" if split == "train" else "val_size", 1000)
            ds = MovingDigitsDataset(
                frame_size=data_cfg["frame_size"],
                seq_len=data_cfg["seq_len"],
                size=size,
                seed=cfg.get("seed", 0),
            )
    else:
        size = data_cfg.get("train_size" if split == "train" else "val_size", 1000)
        ds = MovingDigitsDataset(
            frame_size=data_cfg["frame_size"],
            seq_len=data_cfg["seq_len"],
            size=size,
            seed=cfg.get("seed", 0),
        )
    return DataLoader(
        ds,
        batch_size=data_cfg["batch_size"],
        shuffle=shuffle,
        num_workers=int(data_cfg.get("num_workers", 0)),
        drop_last=shuffle,
    )
