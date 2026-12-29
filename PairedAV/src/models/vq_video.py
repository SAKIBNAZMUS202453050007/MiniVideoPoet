import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorQuantizer(nn.Module):
    """Standard VQ codebook with straight-through estimator."""

    def __init__(self, num_embeddings, embedding_dim, commitment_cost=0.25):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost
        self.codebook = nn.Embedding(num_embeddings, embedding_dim)
        nn.init.uniform_(self.codebook.weight, -1.0 / num_embeddings, 1.0 / num_embeddings)

    def forward(self, x):
        B, C, H, W = x.shape
        flat = x.permute(0, 2, 3, 1).reshape(-1, C)
        dist = (
            torch.sum(flat ** 2, dim=1, keepdim=True)
            + torch.sum(self.codebook.weight ** 2, dim=1)
            - 2 * flat @ self.codebook.weight.t()
        )
        idx = torch.argmin(dist, dim=1)
        quant = self.codebook(idx)
        quant = quant.view(B, H, W, C).permute(0, 3, 1, 2)
        loss = F.mse_loss(quant.detach(), x) + self.commitment_cost * F.mse_loss(quant, x.detach())
        quant = x + (quant - x).detach()
        return quant, loss, idx.view(B, H, W)


class VQVideoEncoder(nn.Module):
    def __init__(self, base_channels=64, emb_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, base_channels, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels * 2, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 2, emb_dim, 3, 1, 1),
        )

    def forward(self, x):
        return self.net(x)


class VQVideoDecoder(nn.Module):
    def __init__(self, base_channels=64, emb_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(emb_dim, base_channels * 2, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 2, base_channels * 2, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_channels * 2, base_channels, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_channels, 3, 4, 2, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.net(x)


class VQVideoModel(nn.Module):
    def __init__(self, codebook_size, emb_dim, base_channels, commitment):
        super().__init__()
        self.enc = VQVideoEncoder(base_channels, emb_dim)
        self.vq = VectorQuantizer(codebook_size, emb_dim, commitment)
        self.dec = VQVideoDecoder(base_channels, emb_dim)

    def forward(self, x):
        z = self.enc(x)
        quant, vq_loss, indices = self.vq(z)
        recon = self.dec(quant)
        return recon, vq_loss, indices

    @torch.no_grad()
    def encode(self, video):
        # video: [B, 3, T, H, W] -> frame-wise encode -> [B, T, h, w] token grid
        B, C, T, H, W = video.shape
        frames = video.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        _, _, idx = self.vq(self.enc(frames))
        return idx.view(B, T, idx.shape[-2], idx.shape[-1])

    @torch.no_grad()
    def decode(self, tokens, latent_shape):
        # tokens: [B, T, h, w]; reconstruct frames
        B, T, h, w = tokens.shape
        flat = tokens.reshape(B * T, h * w)
        quant = self.vq.codebook(flat).reshape(B * T, h, w, -1).permute(0, 3, 1, 2)
        recon = self.dec(quant)
        recon = recon.view(B, T, 3, recon.shape[-2], recon.shape[-1]).permute(0, 2, 1, 3, 4)
        return recon
