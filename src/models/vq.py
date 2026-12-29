"""3D VQ tokenizer: the MAGVIT-v2 stand-in.

Compresses a clip into a grid of discrete codes so that the causal Transformer can
predict them one at a time (VideoPoet section 3.1).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv_block(cin: int, cout: int, stride=(1, 1, 1)) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(cin, cout, 3, padding=1),
        nn.GroupNorm(8, cout),
        nn.SiLU(inplace=True),
        nn.Conv3d(cout, cout, 3, stride=stride, padding=1),
        nn.GroupNorm(8, cout),
        nn.SiLU(inplace=True),
    )


def _up_block(cin: int, cout: int, scale=(1, 2, 2)) -> nn.Sequential:
    return nn.Sequential(
        nn.Upsample(scale_factor=scale, mode="nearest"),
        nn.Conv3d(cin, cout, 3, padding=1),
        nn.GroupNorm(8, cout),
        nn.SiLU(inplace=True),
        nn.Conv3d(cout, cout, 3, padding=1),
        nn.GroupNorm(8, cout),
        nn.SiLU(inplace=True),
    )


class Encoder(nn.Module):
    """(B,3,T,H,W) -> (B,emb_dim,T/2,H/8,W/8)."""

    def __init__(self, in_ch: int = 3, base: int = 64, emb_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            _conv_block(in_ch, base, stride=(1, 1, 1)),
            _conv_block(base, base * 2, stride=(1, 2, 2)),
            _conv_block(base * 2, base * 2, stride=(2, 2, 2)),
            _conv_block(base * 2, base * 2, stride=(1, 2, 2)),
        )
        self.proj = nn.Conv3d(base * 2, emb_dim, 1)

    def forward(self, x):
        return self.proj(self.net(x))


class Decoder(nn.Module):
    """(B,emb_dim,T',H',W') -> (B,3,T,H,W) in [-1,1]."""

    def __init__(self, out_ch: int = 3, base: int = 64, emb_dim: int = 64):
        super().__init__()
        self.proj = nn.Conv3d(emb_dim, base * 2, 1)
        self.net = nn.Sequential(
            _up_block(base * 2, base * 2, scale=(1, 2, 2)),
            _up_block(base * 2, base * 2, scale=(2, 2, 2)),
            _up_block(base * 2, base, scale=(1, 2, 2)),
            nn.Conv3d(base, out_ch, 3, padding=1),
        )

    def forward(self, z):
        return torch.tanh(self.net(self.proj(z)))


class VectorQuantizer(nn.Module):
    """EMA-updated codebook with straight-through gradients."""

    def __init__(
        self,
        codebook_size: int = 1024,
        emb_dim: int = 64,
        commitment: float = 0.25,
        decay: float = 0.99,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.codebook_size = codebook_size
        self.emb_dim = emb_dim
        self.commitment = commitment
        self.decay = decay
        self.eps = eps
        self.register_buffer("codebook", torch.randn(codebook_size, emb_dim) * 0.1)
        self.register_buffer("cluster_size", torch.zeros(codebook_size))
        self.register_buffer("ema_embed", self.codebook.clone())
        self.initialized = False

    @torch.no_grad()
    def init_from_batch(self, flat: torch.Tensor) -> None:
        """Seed the codebook from real encoder outputs instead of random vectors."""
        if flat.shape[0] < self.codebook_size:
            repeats = self.codebook_size // flat.shape[0] + 1
            flat = flat.repeat(repeats, 1)
        selection = flat[torch.randperm(flat.shape[0], device=flat.device)[: self.codebook_size]]
        self.codebook.copy_(selection.detach().to(self.codebook.dtype))
        self.ema_embed.copy_(self.codebook)
        self.cluster_size.fill_(1.0)
        self.initialized = True

    def forward(self, z: torch.Tensor) -> dict:
        b, d, t, h, w = z.shape
        flat = z.permute(0, 2, 3, 4, 1).reshape(-1, d)
        if self.training and not self.initialized:
            self.init_from_batch(flat)
        codebook = self.codebook.to(flat.dtype)
        distance = (
            flat.pow(2).sum(-1, keepdim=True)
            - 2 * flat @ codebook.t()
            + codebook.pow(2).sum(-1)
        )
        indices = distance.argmin(-1)
        quantized = codebook[indices]

        if self.training:
            with torch.no_grad():
                counts = torch.zeros(self.codebook_size, device=flat.device, dtype=flat.dtype)
                counts.index_add_(0, indices, torch.ones_like(indices, dtype=flat.dtype))
                embed_sum = torch.zeros_like(self.codebook).to(flat.dtype)
                embed_sum.index_add_(0, indices, flat.detach())
                self.cluster_size.mul_(self.decay).add_(counts, alpha=1 - self.decay)
                self.ema_embed.mul_(self.decay).add_(embed_sum, alpha=1 - self.decay)
                total = self.cluster_size.sum()
                cluster = (self.cluster_size + self.eps) / (total + self.codebook_size * self.eps) * total
                self.codebook.copy_((self.ema_embed / cluster.unsqueeze(1)).to(self.codebook.dtype))

        commitment_loss = F.mse_loss(flat, quantized.detach())
        straight_through = (flat + (quantized - flat).detach()).reshape(b, t, h, w, d)
        straight_through = straight_through.permute(0, 4, 1, 2, 3).contiguous()

        usage = torch.bincount(indices, minlength=self.codebook_size).float()
        usage = usage / usage.sum().clamp(min=1.0)
        perplexity = torch.exp(-(usage * torch.log(usage + 1e-10)).sum())

        return {
            "z_q": straight_through,
            "indices": indices.view(b, t * h * w),
            "commitment_loss": commitment_loss,
            "perplexity": perplexity.detach(),
            "usage": usage.detach(),
        }


class VQVAE3D(nn.Module):
    def __init__(
        self,
        codebook_size: int = 1024,
        emb_dim: int = 64,
        base_channels: int = 64,
        commitment: float = 0.25,
        ema_decay: float = 0.99,
    ):
        super().__init__()
        self.encoder = Encoder(base=base_channels, emb_dim=emb_dim)
        self.quantizer = VectorQuantizer(codebook_size, emb_dim, commitment, ema_decay)
        self.decoder = Decoder(base=base_channels, emb_dim=emb_dim)

    def forward(self, video: torch.Tensor):
        z = self.encoder(video)
        quantized = self.quantizer(z)
        recon = self.decoder(quantized["z_q"])
        return recon, quantized

    @torch.no_grad()
    def encode(self, video: torch.Tensor) -> torch.Tensor:
        z = self.encoder(video)
        flat = z.permute(0, 2, 3, 4, 1).reshape(-1, self.quantizer.emb_dim)
        distance = (
            flat.pow(2).sum(-1, keepdim=True)
            - 2 * flat @ self.quantizer.codebook.t()
            + self.quantizer.codebook.pow(2).sum(-1)
        )
        indices = distance.argmin(-1)
        return indices.view(video.shape[0], -1)

    @torch.no_grad()
    def decode(self, indices: torch.Tensor, latent_shape) -> torch.Tensor:
        t, h, w = latent_shape
        z_q = self.quantizer.codebook[indices]  # (B, T*H*W, D)
        z_q = z_q.view(indices.shape[0], t, h, w, -1).permute(0, 4, 1, 2, 3)
        return self.decoder(z_q)


@torch.no_grad()
def infer_latent_shape(model: VQVAE3D, seq_len: int, frame_size: int, device) -> tuple:
    dummy = torch.zeros(1, 3, seq_len, frame_size, frame_size, device=device)
    z = model.encoder(dummy)
    return tuple(z.shape[2:])
