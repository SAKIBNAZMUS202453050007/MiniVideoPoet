"""Clip datasets and loaders.

``synthetic`` clips are generated locally from MNIST digits: deterministic per
index, so train/val splits are stable without storing anything, and every clip
carries a caption which gives us a small text-to-video task (VideoPoet task 02).
"""
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

DIGIT_WORDS = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
]


def _resize(array: np.ndarray, size: int) -> np.ndarray:
    tensor = torch.from_numpy(array)[None, None]
    tensor = F.interpolate(tensor, size=(size, size), mode="area")[0, 0]
    return tensor.clamp(0, 1).numpy()


class MovingDigits(Dataset):
    def __init__(
        self,
        root: str = "data",
        split: str = "train",
        size: int = 20000,
        seq_len: int = 16,
        frame_size: int = 64,
        num_digits: int = 2,
        digit_size: int = 28,
        max_speed: float = 2.0,
        seed: int = 0,
        source="synthetic",
    ):
        if digit_size > frame_size:
            raise ValueError("digit_size must not exceed frame_size")
        self.split = split
        self.size = size
        self.seq_len = seq_len
        self.frame_size = frame_size
        self.num_digits = num_digits
        self.digit_size = digit_size
        self.max_speed = max_speed
        self.seed = seed
        self.offset = 0 if split == "train" else 5_000_000

        self.words = DIGIT_WORDS
        if source == "digits":
            from sklearn.datasets import load_digits
            ds = load_digits()
            subset = slice(None, 1450) if split == "train" else slice(1450, None)
            self.images = ds.images[subset] * (255 / 16)
            labels = ds.target[subset]
        elif source in ("letters", "shapes"):
            from PIL import Image, ImageDraw, ImageFont
            self.words = list("ABCDEFGHIJ") if source == "letters" else ["circle", "square", "triangle"]
            tiles = []
            for word in self.words:
                tile = Image.new("L", (32, 32))
                draw = ImageDraw.Draw(tile)
                if word == "circle":
                    draw.ellipse((2,2,29,29), fill=255)
                elif word == "square":
                    draw.rectangle((3,3,28,28), fill=255)
                elif word == "triangle":
                    draw.polygon([(16,1),(1,29),(30,29)], fill=255)
                else:
                    draw.text((16,16), word, font=ImageFont.load_default(size=34), anchor="mm", fill=255)
                tiles.append(np.asarray(tile))
            self.images = np.stack(tiles)
            labels = np.arange(len(tiles))
        else:
            cls = {"synthetic": datasets.MNIST, "fashion": datasets.FashionMNIST}[source]
            ds = cls(root=root, train=(split == "train"), download=True)
            if source == "fashion":
                self.words = ds.classes
            self.images = ds.data.numpy()
            labels = ds.targets.numpy()
        self.index_by_label = {d: np.flatnonzero(labels == d) for d in range(10)}

    def __len__(self) -> int:
        return self.size

    def _render(self, rng: np.random.Generator):
        f, d, n = self.frame_size, self.digit_size, self.num_digits
        labels = rng.integers(0, len(self.words), size=n)
        patches = []
        for label in labels:
            pool = self.index_by_label[int(label)]
            pick = pool[rng.integers(len(pool))]
            patch = self.images[pick].astype(np.float32) / 255.0
            if d != patch.shape[0]:
                patch = _resize(patch, d)
            patches.append(patch)

        max_pos = float(f - d)
        pos = rng.uniform(0.0, max_pos, size=(n, 2))
        speed = rng.uniform(0.5, self.max_speed, size=(n,))
        angle = rng.uniform(0.0, 2 * np.pi, size=(n,))
        vel = np.stack([np.cos(angle), np.sin(angle)], axis=-1) * speed[:, None]

        frames = np.zeros((self.seq_len, f, f), dtype=np.float32)
        for t in range(self.seq_len):
            canvas = frames[t]
            for k in range(n):
                iy, ix = int(round(pos[k, 0])), int(round(pos[k, 1]))
                h = min(d, f - iy)
                w = min(d, f - ix)
                region = canvas[iy:iy + h, ix:ix + w]
                np.maximum(region, patches[k][:h, :w], out=region)
            pos = pos + vel
            for k in range(n):
                for axis in (0, 1):
                    if pos[k, axis] < 0:
                        pos[k, axis] = -pos[k, axis]
                        vel[k, axis] = -vel[k, axis]
                    elif pos[k, axis] > max_pos:
                        pos[k, axis] = 2 * max_pos - pos[k, axis]
                        vel[k, axis] = -vel[k, axis]
        return frames, labels

    def __getitem__(self, index: int):
        rng = np.random.default_rng(self.seed + self.offset + index)
        frames, labels = self._render(rng)
        video = torch.from_numpy(frames).unsqueeze(0).repeat(3, 1, 1, 1)
        video = video * 2.0 - 1.0
        words = [self.words[int(v)] for v in labels]
        if len(words) == 1:
            caption = f"a {words[0]} moving"
        else:
            caption = "a " + " and a ".join(words) + " moving"
        return {
            "video": video,
            "caption": caption,
            "labels": torch.from_numpy(labels).long(),
        }


class ClipFolder(Dataset):
    """Short video files resampled to a fixed clip length."""

    EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm")

    def __init__(self, root: str, seq_len: int = 16, frame_size: int = 64, caption: str = "a video clip"):
        if not os.path.isdir(root):
            raise FileNotFoundError(f"video_dir not found: {root}")
        self.paths = sorted(
            os.path.join(root, name)
            for name in os.listdir(root)
            if name.lower().endswith(self.EXTENSIONS)
        )
        if not self.paths:
            raise FileNotFoundError(f"no clips with extension {self.EXTENSIONS} in {root}")
        self.seq_len = seq_len
        self.frame_size = frame_size
        self.caption = caption

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        from torchvision.io import read_video

        frames, _, _ = read_video(self.paths[index], pts_unit="sec", output_format="TCHW")
        if frames.shape[0] < 2:
            frames = frames.repeat(2, 1, 1, 1)
        picks = torch.linspace(0, frames.shape[0] - 1, self.seq_len).round().long()
        clip = frames[picks].float() / 255.0
        clip = F.interpolate(clip, size=(self.frame_size, self.frame_size), mode="area")
        clip = clip.permute(1, 0, 2, 3).contiguous()
        return {
            "video": clip * 2.0 - 1.0,
            "caption": self.caption,
            "labels": torch.zeros(1).long(),
        }


class PackedClips(Dataset):
    """Exact float32 grayscale clips used in the comparison."""
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as archive:
            self.frames = torch.from_numpy(archive["frames"])
            self.captions = archive["captions"].tolist()
            self.labels = torch.from_numpy(archive["labels"])

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, index):
        return dict(video=self.frames[index].unsqueeze(0).repeat(3,1,1,1),
                    caption=self.captions[index], labels=self.labels[index])


def build_dataset(cfg: dict, split: str) -> Dataset:
    data_cfg = cfg["data"]
    if data_cfg.get("source") == "packed":
        return PackedClips(os.path.join(data_cfg["root"], split + ".npz"))
    if data_cfg.get("source", "synthetic") == "folder":
        return ClipFolder(
            data_cfg["video_dir"], data_cfg["seq_len"], data_cfg["frame_size"]
        )
    if data_cfg.get("source") == "mixed":
        sources = data_cfg["sources"]
        key = split + "_size"
        count, extra = divmod(data_cfg[key], len(sources))
        return torch.utils.data.ConcatDataset([
            build_dataset(dict(cfg, seed=cfg["seed"] + i * 100000,
                               data={**data_cfg, "source": name, key: count + int(i < extra)}), split)
            for i, name in enumerate(sources)
        ])
    return MovingDigits(
        source=data_cfg.get("source", "synthetic"),
        root=data_cfg.get("root", "data"),
        split=split,
        size=data_cfg["train_size"] if split == "train" else data_cfg["val_size"],
        seq_len=data_cfg["seq_len"],
        frame_size=data_cfg["frame_size"],
        num_digits=data_cfg.get("num_digits", 2),
        digit_size=data_cfg.get("digit_size", 28),
        max_speed=data_cfg.get("max_speed", 2.0),
        seed=cfg.get("seed", 0),
    )


def build_loader(cfg: dict, split: str, batch_size: int = None, shuffle: bool = None) -> DataLoader:
    dataset = build_dataset(cfg, split)
    batch_size = batch_size or cfg["data"]["batch_size"]
    if shuffle is None:
        shuffle = split == "train"
    workers = int(cfg["data"].get("num_workers", 0))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        drop_last=shuffle,
        persistent_workers=workers > 0,
        pin_memory=torch.cuda.is_available(),
    )
