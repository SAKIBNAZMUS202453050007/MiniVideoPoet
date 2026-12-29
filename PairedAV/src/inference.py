import os

import torch

from .models.ar import TASK_IDS, MultiModalAR
from .models.superres import TokenSuperRes
from .models.vq_audio import VQAudioModel
from .models.vq_video import VQVideoModel
from .text_encoder import TextEncoder
from .utils import get_device


class Pipeline:
    def __init__(self, cfg, out_dir):
        self.cfg = cfg
        self.out_dir = out_dir
        self.device = get_device()
        tok = cfg["tokenizer"]
        aud = cfg["audio_tokenizer"]
        ar = cfg["ar"]

        self.vv = VQVideoModel(
            codebook_size=tok["codebook_size"],
            emb_dim=tok["emb_dim"],
            base_channels=tok["base_channels"],
            commitment=tok["commitment"],
        ).to(self.device)
        self.va = VQAudioModel(
            codebook_size=aud["codebook_size"],
            emb_dim=aud["emb_dim"],
            base_channels=aud["base_channels"],
            commitment=aud["commitment"],
        ).to(self.device)

        vv_path = os.path.join(out_dir, "vq_video_best.pt")
        va_path = os.path.join(out_dir, "vq_audio_best.pt")
        # Real 48x48 frames go through two stride-2 convolutions -> 12x12 latent
        # grid (144 tokens/frame). Old checkpoints may carry a stale latent_shape,
        # so derive the grid from the configured frame size instead of trusting it.
        import math
        frame_size = int(cfg["data"].get("frame_size", 48))
        grid = frame_size // 4
        self.latent_shape = (grid, grid)
        if os.path.exists(vv_path):
            ckpt = torch.load(vv_path, map_location=self.device)
            self.vv.load_state_dict(ckpt["model"])
            saved = ckpt.get("latent_shape", None)
            if saved is not None:
                # Only adopt a saved grid if it matches the expected frame size.
                if saved[0] == grid and saved[1] == grid:
                    self.latent_shape = tuple(saved)
        if os.path.exists(va_path):
            self.va.load_state_dict(torch.load(va_path, map_location=self.device)["model"])

        text_cpu = bool(ar.get("text_on_cpu", False))
        text_dev = "cpu" if text_cpu else self.device
        self.text_enc = TextEncoder(ar.get("text_model", ""), self.device, ar.get("text_dim", 384),
                                    encode_device=text_dev)
        self.model = MultiModalAR(
            vocab_size=tok["codebook_size"],
            d_model=ar["d_model"],
            n_layers=ar["n_layers"],
            n_heads=ar["n_heads"],
            max_len=ar["max_len"],
            text_dim=self.text_enc.dim,
        ).to(self.device)
        ar_path = os.path.join(out_dir, "ar_best.pt")
        if os.path.exists(ar_path):
            self.model.load_state_dict(torch.load(ar_path, map_location=self.device)["model"])

        self.superres = None
        if cfg.get("superres", {}).get("enable", False):
            sr_ckpt = None
            sr_path = os.path.join(out_dir, "superres_best.pt")
            if os.path.exists(sr_path):
                sr_ckpt = torch.load(sr_path, map_location=self.device)
                sr_len = sr_ckpt["pos_emb"].shape[1]
            else:
                sr_len = ar["max_len"]
            sr = TokenSuperRes(
                codebook_size=tok["codebook_size"],
                emb_dim=ar["d_model"],
                max_len=sr_len,
            ).to(self.device)
            if sr_ckpt is not None:
                sr.load_state_dict(sr_ckpt)
            self.superres = sr
            self.superres.eval()

        self.vv.eval()
        self.va.eval()
        self.model.eval()

    @torch.no_grad()
    def generate(self, task, num_samples=1, temperature=1.0, top_k=64, seed=None,
                 vis_prefix=None, aud_prefix=None, caption=None, mask=None, max_new=None):
        if seed is not None:
            torch.manual_seed(seed)
        text_vec = None
        if caption is not None:
            caps = caption if isinstance(caption, list) else [caption]
            text_vec = self.text_enc.encode(caps)

        # Build the conditioning token prefix for conditional tasks.
        max_len = int(self.cfg["ar"]["max_len"])
        vis_per_frame = int(self.cfg["ar"].get("vis_per_frame", self.latent_shape[0] * self.latent_shape[1]))
        if vis_prefix is not None:
            vis_prefix = vis_prefix.to(self.device)
        else:
            vis_prefix = torch.zeros(num_samples, 0, dtype=torch.long, device=self.device)
        if aud_prefix is not None:
            aud_prefix = aud_prefix.to(self.device)
        else:
            aud_prefix = torch.zeros(num_samples, 0, dtype=torch.long, device=self.device)

        # For audio-conditioned tasks use only a short audio prefix: the AR
        # window (max_len) cannot hold all 4000 audio tokens, and a full-audio
        # prefix would leave no room to generate visual tokens.
        if task == "a2v":
            aud_prefix = aud_prefix[:, : vis_per_frame]
        elif task == "av_continue":
            aud_prefix = aud_prefix[:, : vis_per_frame]

        if task == "av_continue":
            prefix = torch.cat([vis_prefix[:, :vis_per_frame], aud_prefix], dim=1)
        else:
            prefix = torch.cat([vis_prefix, aud_prefix], dim=1)

        if max_new is None:
            h, w = self.latent_shape
            seq_len = int(self.cfg["data"]["seq_len"])
            aud_len = int(self.cfg["data"].get("audio_tokens", 4000))
            max_new = min(max_len - 1, seq_len * h * w + aud_len)
        # Keep the full sequence inside the AR position window (matches training).
        max_new = max(0, min(max_new, max_len - prefix.shape[1] - 1))
        task_id = torch.full((num_samples,), TASK_IDS[task], device=self.device)

        # Unconditional / text-only tasks start from an initial seed token so the
        # decoder has at least one context position to predict the next token from.
        if prefix.shape[1] == 0:
            seed = torch.zeros(num_samples, 1, dtype=torch.long, device=self.device)
            tokens = torch.cat([seed, prefix], dim=1)
        else:
            tokens = prefix

        def model_logits(cur):
            return self.model(cur, task_id, text_vec)[:, -1, :]

        for _ in range(max_new):
            logits = model_logits(tokens)
            logits = logits / max(temperature, 1e-5)
            if top_k and top_k < logits.shape[-1]:
                cutoff = torch.topk(logits, top_k, dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < cutoff, float("-inf"))
            probs = torch.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1)
            tokens = torch.cat([tokens, nxt], dim=1)

        # Super-resolution head is trained on visual tokens only, so leave audio
        # tokens (v2a) and audio-conditioned sequences untouched.
        if self.superres is not None and task not in ("v2a", "a2v", "av_continue"):
            tokens = self.superres.upsample(tokens, temperature=temperature, top_k=top_k)
        return tokens

    @torch.no_grad()
    def decode_to_media(self, tokens, task, out_path, fps=8, audio_sr=16000,
                        prefix_len=0, prefix_vis_frames=0):
        """Split a generated token sequence into visual / audio tokens and
        decode them to a GIF frame sequence + WAV file. Returns paths."""
        import numpy as np
        import soundfile as sf

        B, T = tokens.shape
        h, w = self.latent_shape
        vis_per_frame = h * w
        # The conditioning visual prefix is the first frame(s) the model sees;
        # keep them in the visual output so image-conditioned tasks still emit
        # an image, then drop the conditioning audio prefix from the tail.
        vis_tokens = tokens[:, :prefix_vis_frames * vis_per_frame]
        tail = tokens[:, prefix_len:]
        tail_frames = tail.shape[1] // vis_per_frame
        vis_tokens = torch.cat([vis_tokens, tail[:, : tail_frames * vis_per_frame]], dim=1)
        aud_tokens = tail[:, tail_frames * vis_per_frame:]
        seq_len = max(1, vis_tokens.shape[1] // vis_per_frame)

        gif_path = wav_path = None
        if task == "v2a":
            aud_tokens = tokens
        if task != "v2a" and vis_tokens.numel() > 0:
            # Keep only whole frames so the reshape always matches the latent grid.
            n_frames = vis_tokens.shape[1] // (h * w)
            if n_frames > 0:
                vis_flat = vis_tokens[:, : n_frames * h * w]
                vis = vis_flat.reshape(B, n_frames, h, w)
                recon = self.vv.decode(vis, self.latent_shape).cpu()
                recon = (recon.clamp(-1.0, 1.0) + 1.0) / 2.0
                frames = recon[0].permute(1, 2, 3, 0).numpy()  # [T, H, W, 3]
                frames = (frames * 255).clip(0, 255).astype(np.uint8)
                gif_path = out_path + ".gif"
                self._save_gif(frames, gif_path, fps=fps)

        if task not in ("t2v", "i2v", "inpaint", "outpaint", "stylize") and aud_tokens.numel() > 0:
            wav = self.va.decode(aud_tokens).cpu().squeeze(1).numpy()
            wav = np.clip(wav[0], -1.0, 1.0)
            wav_path = out_path + ".wav"
            sf.write(wav_path, wav, audio_sr)
        return gif_path, wav_path

    @staticmethod
    def _save_gif(frames, path, fps=8):
        from PIL import Image

        imgs = [Image.fromarray(f) for f in frames]
        imgs[0].save(
            path, save_all=True, append_images=imgs[1:],
            duration=max(int(1000 / fps), 10), loop=0,
        )
