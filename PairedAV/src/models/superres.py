import torch
import torch.nn as nn
import torch.nn.functional as F


class TokenSuperRes(nn.Module):
    """Lightweight token-space upsampler: maps low-res token grids toward a
    higher-resolution token sequence. Used as a proof-of-concept super-resolution
    head on top of the AR-generated visual tokens.
    """

    def __init__(self, codebook_size, emb_dim=128, n_layers=3, n_heads=4, max_len=8192):
        super().__init__()
        self.emb_dim = emb_dim
        self.token_emb = nn.Embedding(codebook_size, emb_dim)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, emb_dim) * 0.02)
        block = nn.TransformerEncoderLayer(
            d_model=emb_dim,
            nhead=n_heads,
            dim_feedforward=4 * emb_dim,
            dropout=0.1,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(block, n_layers)
        self.out_head = nn.Linear(emb_dim, codebook_size)

    def forward(self, tokens):
        B, T = tokens.shape
        x = self.token_emb(tokens) + self.pos_emb[:, :T]
        x = self.encoder(x)
        return self.out_head(x)

    @torch.no_grad()
    def upsample(self, tokens, temperature=0.7, top_k=64):
        logits = self.forward(tokens)
        B, T, V = logits.shape
        vals, indices = torch.topk(logits, top_k, dim=-1)
        probs = F.softmax(vals / max(temperature, 1e-5), dim=-1)
        probs = probs.reshape(B * T, top_k)
        sample_idx = torch.multinomial(probs, num_samples=1).squeeze(-1)
        sample_idx = sample_idx.reshape(B, T, 1)
        return torch.gather(indices, -1, sample_idx).squeeze(-1)
