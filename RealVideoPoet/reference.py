"""Existing VideoPoet_Lite reference decoder, adapted for inference."""
import torch, math
from torch import nn
import torch.nn.functional as F
VOCAB=529
class RoPE(nn.Module):
    def __init__(self, dim, max_len=1200):
        super().__init__()
        inv = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        freqs = torch.outer(torch.arange(max_len).float(), inv)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, x, offset=0):
        n = x.shape[-2]
        half = x.shape[-1] // 2
        cos = self.cos[offset:offset + n].to(x.dtype)[None, None]
        sin = self.sin[offset:offset + n].to(x.dtype)[None, None]
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class Attention(nn.Module):
    def __init__(self, d, heads, dropout=0.0):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.rope = RoPE(self.dh)
        self.dropout = dropout

    def forward(self, x, cache=None, offset=0):
        b, n, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=2)
        q = q.view(b, n, self.h, self.dh).transpose(1, 2)
        k = k.view(b, n, self.h, self.dh).transpose(1, 2)
        v = v.view(b, n, self.h, self.dh).transpose(1, 2)
        q, k = self.rope(q, offset), self.rope(k, offset)
        if cache is not None:
            prev_k, prev_v = cache
            k = torch.cat([prev_k, k], dim=2)
            v = torch.cat([prev_v, v], dim=2)
        new_cache = (k, v)
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=(cache is None and n > 1),
            dropout_p=self.dropout if self.training else 0.0)
        out = out.transpose(1, 2).reshape(b, n, d)
        return self.proj(out), new_cache


class Block(nn.Module):
    def __init__(self, d, heads, mult=2.67, dropout=0.0):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.attn = Attention(d, heads, dropout)
        self.n2 = nn.LayerNorm(d)
        hidden = int(d * mult) // 8 * 8
        self.mlp = nn.Sequential(
            nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d))

    def forward(self, x, cache=None, offset=0):
        h, cache = self.attn(self.n1(x), cache, offset)
        x = x + h
        return x + self.mlp(self.n2(x)), cache


class VideoLM(nn.Module):
    def __init__(self, d=384, layers=8, heads=6, ctx=1100, dropout=0.0):
        super().__init__()
        self.ctx = ctx
        self.emb = nn.Embedding(VOCAB, d)
        self.blocks = nn.ModuleList([Block(d, heads, dropout=dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, VOCAB, bias=False)
        self.head.weight = self.emb.weight                    # weight tying
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, caches=None, offset=0):
        x = self.emb(idx)
        new_caches = []
        for i, blk in enumerate(self.blocks):
            x, c = blk(x, None if caches is None else caches[i], offset)
            new_caches.append(c)
        return self.head(self.norm(x)), new_caches


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
class TextLM(VideoLM):
    def __init__(self, d=384, layers=8, heads=6, ctx=1200, dropout=0.0, text_dim=512):
        super().__init__(d, layers, heads, ctx, dropout)
        self.text_proj = torch.nn.Sequential(
            torch.nn.Linear(text_dim, text_dim),
            torch.nn.GELU(),
            torch.nn.Linear(text_dim, d, bias=False),
            torch.nn.LayerNorm(d),
        )
        for m in self.text_proj:
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)

    def forward(self, idx, text=None, caches=None, offset=0):
        x = self.emb(idx)
        if text is not None and offset == 0:
            x = x.clone()
            x[:, 0, :] = x[:, 0, :] + self.text_proj(text).to(x.dtype)
        new_caches = []
        for i, blk in enumerate(self.blocks):
            x, c = blk(x, None if caches is None else caches[i], offset)
            new_caches.append(c)
        return self.head(self.norm(x)), new_caches


