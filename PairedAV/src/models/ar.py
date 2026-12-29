import torch
import torch.nn as nn

TASK_IDS = {
    "uncond": 0,
    "t2v": 1,
    "i2v": 2,
    "future": 3,
    "inpaint": 4,
    "outpaint": 5,
    "stylize": 6,
    "a2v": 7,
    "v2a": 8,
    "av_continue": 9,
}


class MultiModalAR(nn.Module):
    """Decoder-only multimodal autoregressive transformer.

    Predicts the next discrete token (visual or audio) conditioned on the
    task embedding and an optional text embedding. Causal self-attention is
    applied via an upper-triangular mask. The text signal passes through a
    two-layer MLP and a learned per-dimension gate before being added to the
    token states, so the text can modulate rather than simply bias every token.
    """

    def __init__(self, vocab_size, d_model, n_layers, n_heads, max_len, text_dim=384):
        super().__init__()
        self.max_len = max_len
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        self.task_emb = nn.Embedding(len(TASK_IDS), d_model)
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
        )
        self.text_gate = nn.Linear(text_dim, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=0.12,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, n_layers)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, tokens, task_ids, text_cond=None):
        B, T = tokens.shape
        x = self.token_emb(tokens) + self.pos_emb[:, :T] + self.task_emb(task_ids).unsqueeze(1)
        if text_cond is not None:
            text_vec = self.text_proj(text_cond)
            gate = torch.sigmoid(self.text_gate(text_cond))
            x = x + (gate * text_vec).unsqueeze(1)
        mask = torch.triu(torch.ones(T, T, device=tokens.device, dtype=torch.bool), diagonal=1)
        out = self.transformer(x, mask=mask)
        return self.head(self.ln_f(out))
