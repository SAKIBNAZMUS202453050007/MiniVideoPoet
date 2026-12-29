"""Shared inference helpers: load both stages, build prefixes, sample, decode."""
import os

import torch

from .models.ar import TokenLayout, VideoPoetAR, make_prefix
from .models.vq import VQVAE3D
from .text_encoder import TextEncoder


class Pipeline:
    def __init__(self, cfg: dict, out_dir: str, device):
        self.cfg = cfg
        self.device = device
        tok_cfg = cfg["tokenizer"]
        ar_cfg = cfg["ar"]

        checkpoint = torch.load(os.path.join(out_dir, "tokenizer_best.pt"), map_location=device)
        self.tokenizer = VQVAE3D(
            codebook_size=tok_cfg["codebook_size"],
            emb_dim=tok_cfg["emb_dim"],
            base_channels=tok_cfg["base_channels"],
            commitment=tok_cfg["commitment"],
            ema_decay=tok_cfg["ema_decay"],
        ).to(device)
        self.tokenizer.load_state_dict(checkpoint["model"])
        self.tokenizer.eval()
        self.latent_shape = tuple(checkpoint["latent_shape"])
        self.tokens_per_frame = self.latent_shape[1] * self.latent_shape[2]
        self.tokens_per_clip = (
            self.latent_shape[0] * self.latent_shape[1] * self.latent_shape[2]
        )
        self.n_frames = self.latent_shape[0]
        self.codebook_size = int(tok_cfg["codebook_size"])

        ar_checkpoint = torch.load(os.path.join(out_dir, "ar_last.pt"), map_location=device)
        self.ar_cfg = ar_checkpoint["config"]["ar"]
        self.text_kind = ar_checkpoint.get("text_kind", "none")
        text_dim = int(ar_checkpoint.get("text_dim", 384))
        self.layout = TokenLayout(self.codebook_size)
        self.model = VideoPoetAR(
            broadcast_text=self.ar_cfg.get("broadcast_text", False),
            architecture=self.ar_cfg.get("architecture","transformer"),
            vocab_size=self.layout.vocab_size,
            d_model=self.ar_cfg["d_model"],
            n_layers=self.ar_cfg["n_layers"],
            n_heads=self.ar_cfg["n_heads"],
            max_len=self.ar_cfg["max_len"],
            dropout=self.ar_cfg["dropout"],
            text_dim=text_dim,
            text_token_id=self.layout.text,
        ).to(device)
        self.model.load_state_dict(ar_checkpoint["model"])
        self.model.eval()

        self.text_encoder = None
        if self.text_kind != "none":
            self.text_encoder = TextEncoder(self.ar_cfg.get("text_model", ""), device)
            if self.text_encoder.kind != self.text_kind:
                print(
                    f"[pipeline] text encoder is '{self.text_encoder.kind}' but the model was "
                    f"trained with '{self.text_kind}'; text conditioning will be degraded"
                )

    def encode_video(self, video: torch.Tensor) -> torch.Tensor:
        return self.tokenizer.encode(video.to(self.device))

    def decode_codes(self, codes: torch.Tensor) -> torch.Tensor:
        return self.tokenizer.decode(codes.to(self.device), self.latent_shape)

    @torch.no_grad()
    def generate(
        self,
        task: str,
        prefix_codes: torch.Tensor = None,
        captions=None,
        num_samples: int = 1,
        temperature: float = 1.0,
        top_k: int = 64,
        seed: int = None,
    ) -> torch.Tensor:
        """Returns full clip codes (B, tokens_per_clip)."""
        if task == "t2v" and self.text_encoder is None:
            raise RuntimeError("model was trained without text conditioning")
        if prefix_codes is not None:
            prefix_codes = prefix_codes.to(self.device).long()
            if prefix_codes.dim() == 1:
                prefix_codes = prefix_codes[None]
            num_samples = prefix_codes.shape[0]
        if seed is not None:
            torch.manual_seed(seed)

        if task == "t2v":
            captions = captions if isinstance(captions, list) else [captions]
            if len(captions) == 1 and num_samples > 1:
                captions = captions * num_samples
            text_vectors = self.text_encoder.encode(captions)
            prefix_lists = [make_prefix(self.layout, task) for _ in captions]
            n_prefix = 0
        else:
            if prefix_codes is None:
                prefix_lists = [make_prefix(self.layout, task) for _ in range(num_samples)]
                n_prefix = 0
            else:
                prefix_lists = [
                    make_prefix(self.layout, task, prefix_codes[i].tolist())
                    for i in range(num_samples)
                ]
                n_prefix = prefix_codes.shape[1]
            text_vectors = None

        input_ids = torch.tensor(prefix_lists, dtype=torch.long, device=self.device)
        n_new = self.tokens_per_clip - n_prefix
        generated = self.model.generate(
            input_ids,
            n_new,
            self.codebook_size,
            temperature=temperature,
            top_k=top_k,
            text=text_vectors,
        )
        if prefix_codes is not None and n_prefix > 0:
            return torch.cat([prefix_codes, generated], dim=1)
        return generated
