import torch, numpy as np
from torch import nn
import torch.nn.functional as F
CODEBOOK, GRID, SIZE = 512, 8, 64
class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, ch)
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


class Encoder(nn.Module):
    def __init__(self, ch=64, z=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, ch, 4, 2, 1),            # 32
            nn.GroupNorm(8, ch), nn.SiLU(),
            ResBlock(ch),
            nn.Conv2d(ch, ch * 2, 4, 2, 1),       # 16
            nn.GroupNorm(8, ch * 2), nn.SiLU(),
            ResBlock(ch * 2),
            nn.Conv2d(ch * 2, ch * 2, 4, 2, 1),   # 8
            nn.GroupNorm(8, ch * 2), nn.SiLU(),
            ResBlock(ch * 2),
            nn.Conv2d(ch * 2, z, 1),
        )

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, ch=64, z=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(z, ch * 2, 3, padding=1),
            ResBlock(ch * 2),
            nn.Upsample(scale_factor=2, mode="nearest"),   # 16
            nn.Conv2d(ch * 2, ch * 2, 3, padding=1),
            nn.GroupNorm(8, ch * 2), nn.SiLU(),
            ResBlock(ch * 2),
            nn.Upsample(scale_factor=2, mode="nearest"),   # 32
            nn.Conv2d(ch * 2, ch, 3, padding=1),
            nn.GroupNorm(8, ch), nn.SiLU(),
            ResBlock(ch),
            nn.Upsample(scale_factor=2, mode="nearest"),   # 64
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.GroupNorm(8, ch), nn.SiLU(),
            nn.Conv2d(ch, 3, 1),
        )

    def forward(self, z):
        return self.net(z)


class VectorQuantizer(nn.Module):
    """EMA codebook with cosine matching and dead-code restarts.

    Matching on the unit sphere keeps the distance scale independent of the
    encoder's output magnitude, and re-seeding unused codes is what prevents
    the collapse to a handful of codes that is otherwise typical on small data.
    """

    def __init__(self, k=CODEBOOK, dim=64, decay=0.99, eps=1e-5):
        super().__init__()
        self.k, self.dim, self.decay, self.eps = k, dim, decay, eps
        embed = F.normalize(torch.randn(k, dim), dim=1)
        self.register_buffer("embed", embed)
        self.register_buffer("cluster_size", torch.ones(k) * 1e-3)
        self.register_buffer("embed_avg", embed.clone())
        self.last_z = None

    def forward(self, z):
        z = z.permute(0, 2, 3, 1).reshape(-1, self.dim)
        zn = F.normalize(z, dim=1)
        sim = zn @ F.normalize(self.embed, dim=1).t()
        idx = sim.argmax(1)
        if self.training:
            self.last_z = zn.detach()
            # index_add instead of an explicit one-hot matmul: same update,
            # without an 8 MB temporary for every training step
            counts = torch.bincount(idx, minlength=self.k).to(z.dtype)
            sums = torch.zeros_like(self.embed).index_add_(0, idx, zn)
            self.cluster_size.mul_(self.decay).add_(counts, alpha=1 - self.decay)
            self.embed_avg.mul_(self.decay).add_(sums, alpha=1 - self.decay)
            n = self.cluster_size.sum()
            cluster = ((self.cluster_size + self.eps) / (n + self.k * self.eps) * n).unsqueeze(1)
            self.embed.copy_(F.normalize(self.embed_avg / cluster, dim=1))
        quant = self.embed[idx]
        codebook_loss = F.mse_loss(quant.detach(), zn)
        commit_loss = F.mse_loss(zn, quant.detach())
        quant = zn + (quant - zn).detach()
        out = quant.reshape(-1, GRID, GRID, self.dim).permute(0, 3, 1, 2)
        return out, idx.reshape(-1, GRID, GRID), codebook_loss, commit_loss

    @torch.no_grad()
    def restart_dead(self, threshold=0.6):
        dead = (self.cluster_size < threshold).nonzero().flatten()
        if dead.numel() == 0 or self.last_z is None:
            return 0
        pick = self.last_z[torch.randint(0, self.last_z.shape[0], (dead.numel(),),
                                          device=self.last_z.device)]
        self.embed[dead] = pick
        self.embed_avg[dead] = pick
        self.cluster_size[dead] = 1.0
        return int(dead.numel())


class VQVAE(nn.Module):
    def __init__(self, ch=64, z=64):
        super().__init__()
        self.enc = Encoder(ch, z)
        self.quant = VectorQuantizer(dim=z)
        self.dec = Decoder(ch, z)

    def forward(self, x):
        z = self.enc(x)
        q, idx, cb, cm = self.quant(z)
        return self.dec(q), idx, cb, cm

    @torch.no_grad()
    def encode(self, x):
        _, idx = self.forward_q(x)
        return idx

    @torch.no_grad()
    def forward_q(self, x):
        z = self.enc(x)
        q, idx, _, _ = self.quant(z)
        return q, idx

    @torch.no_grad()
    def decode_ids(self, idx):
        z = self.quant.embed[idx.reshape(-1)].reshape(
            idx.shape[0], GRID, GRID, -1).permute(0, 3, 1, 2)
        return self.dec(z)
class Residual(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(ch, ch, 3, padding=1))

    def forward(self, x):
        return x + self.body(x)


class SuperRes(nn.Module):
    """2x upsampler: conv stem, six residual blocks, sub-pixel output."""

    def __init__(self, ch=64, blocks=4):
        super().__init__()
        self.stem = nn.Conv2d(3, ch, 3, padding=1)
        self.body = nn.Sequential(*[Residual(ch) for _ in range(blocks)])
        self.up = nn.Sequential(nn.Conv2d(ch, ch * 4, 3, padding=1), nn.PixelShuffle(2),
                                nn.SiLU(), nn.Conv2d(ch, 3, 3, padding=1))

    def forward(self, x_lo, base_up):
        return base_up + self.up(self.body(self.stem(x_lo)))


