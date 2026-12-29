import torch
import torch.nn as nn
import torch.nn.functional as F


class AudioVQEncoder(nn.Module):
    def __init__(self, base_channels=64, emb_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, base_channels, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(base_channels, base_channels * 2, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(base_channels * 2, emb_dim, 3, 1, 1),
        )

    def forward(self, x):
        return self.net(x)


class AudioVQDecoder(nn.Module):
    def __init__(self, base_channels=64, emb_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(emb_dim, base_channels * 2, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(base_channels * 2, base_channels, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(base_channels, 1, 4, 2, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.net(x)


class AudioVectorQuantizer(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, commitment_cost=0.25):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost
        self.codebook = nn.Embedding(num_embeddings, embedding_dim)
        nn.init.uniform_(self.codebook.weight, -1.0 / num_embeddings, 1.0 / num_embeddings)

    def forward(self, x):
        B, C, T = x.shape
        flat = x.permute(0, 2, 1).reshape(-1, C)
        dist = (
            torch.sum(flat ** 2, dim=1, keepdim=True)
            + torch.sum(self.codebook.weight ** 2, dim=1)
            - 2 * flat @ self.codebook.weight.t()
        )
        idx = torch.argmin(dist, dim=1)
        quant = self.codebook(idx)
        quant = quant.view(B, T, C).permute(0, 2, 1)
        loss = F.mse_loss(quant.detach(), x) + self.commitment_cost * F.mse_loss(quant, x.detach())
        quant = x + (quant - x).detach()
        return quant, loss, idx.view(B, T)


class VQAudioModel(nn.Module):
    def __init__(self, codebook_size, emb_dim, base_channels, commitment):
        super().__init__()
        self.enc = AudioVQEncoder(base_channels, emb_dim)
        self.vq = AudioVectorQuantizer(codebook_size, emb_dim, commitment)
        self.dec = AudioVQDecoder(base_channels, emb_dim)

    def forward(self, x):
        z = self.enc(x)
        quant, vq_loss, indices = self.vq(z)
        recon = self.dec(quant)
        return recon, vq_loss, indices

    @torch.no_grad()
    def encode(self, wav):
        _, _, idx = self.vq(self.enc(wav))
        return idx

    @torch.no_grad()
    def decode(self, indices):
        B, T = indices.shape
        quant = self.vq.codebook(indices).reshape(B, T, -1).permute(0, 2, 1)
        return self.dec(quant)
