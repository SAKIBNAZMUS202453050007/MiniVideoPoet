"""Decoder-only Transformer over discrete visual codes.

Sequence layout (one entry per clip):

    [BOS][TASK] ([TEXT]) ([prefix codes]) [SEP] target codes... [EOS]

Loss is applied only from the token after ``[SEP]``. The same weights therefore
serve unconditioned generation, image-to-video, future prediction and
text-to-video, which is the paper's task-token idea at reduced scale.
"""
import torch
import torch.nn as nn

TASKS = ("uncond", "i2v", "future", "t2v")


class TokenLayout:
    def __init__(self, codebook_size: int):
        c = int(codebook_size)
        self.codebook_size = c
        self.bos = c
        self.sep = c + 1
        self.eos = c + 2
        self.text = c + 3
        self._task_ids = {
            "uncond": c + 4,
            "i2v": c + 5,
            "future": c + 6,
            "t2v": c + 7,
        }
        self.vocab_size = c + 8

    def task_token(self, task: str) -> int:
        return self._task_ids[task]


class VideoPoetAR(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 384,
        n_layers: int = 8,
        n_heads: int = 8,
        max_len: int = 1024,
        dropout: float = 0.1,
        text_dim: int = 384,
        text_token_id: int = 0,
        architecture="transformer",
        broadcast_text=False,
    ):
        super().__init__()
        self.max_len = max_len
        self.text_token_id = text_token_id
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.text_proj = nn.Linear(text_dim, d_model)
        self.broadcast_text = broadcast_text
        self.architecture = architecture
        if architecture == "transformer":
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=4 * d_model,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        else:
            recurrent = {"gru": nn.GRU, "lstm": nn.LSTM, "rnn": nn.RNN}[architecture]
            self.blocks = recurrent(d_model, d_model, n_layers, batch_first=True, dropout=dropout)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, input_ids: torch.Tensor, text: torch.Tensor = None) -> torch.Tensor:
        batch, length = input_ids.shape
        if length > self.max_len:
            raise ValueError(f"sequence length {length} exceeds max_len {self.max_len}")
        positions = torch.arange(length, device=input_ids.device)
        hidden = self.tok_emb(input_ids) + self.pos_emb(positions)[None]
        if text is not None:
            placeholder = (input_ids == self.text_token_id).unsqueeze(-1)
            if placeholder.any():
                projected = self.text_proj(text).unsqueeze(1).expand_as(hidden)
                if self.broadcast_text:
                    hidden = hidden + projected
                else:
                    hidden = torch.where(placeholder, projected, hidden)
        if self.architecture != "transformer":
            hidden, _ = self.blocks(hidden)
            return self.head(self.ln_f(hidden))
        causal = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=input_ids.device), diagonal=1
        )
        hidden = self.blocks(hidden, mask=causal)
        return self.head(self.ln_f(hidden))

    @torch.no_grad()
    def generate(
        self,
        prefix_ids: torch.Tensor,
        n_new: int,
        codebook_size: int,
        temperature: float = 1.0,
        top_k: int = 0,
        text: torch.Tensor = None,
    ) -> torch.Tensor:
        """Autoregressively sample ``n_new`` visual codes (no specials emitted)."""
        ids = prefix_ids
        outputs = []
        for _ in range(n_new):
            logits = self.forward(ids, text=text)[:, -1, :codebook_size]
            logits = logits / max(temperature, 1e-5)
            if top_k and top_k < codebook_size:
                cutoff = torch.topk(logits, top_k, dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < cutoff, float("-inf"))
            probs = torch.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            ids = torch.cat([ids, nxt], dim=1)
            outputs.append(nxt)
        return torch.cat(outputs, dim=1)


class TaskBatcher:
    """Builds task-formatted training sequences for one task at a time."""

    def __init__(self, layout: TokenLayout, tokens_per_frame: int, tokens_per_clip: int, use_text: bool):
        self.layout = layout
        self.tpf = tokens_per_frame
        self.tpc = tokens_per_clip
        self.use_text = use_text

    def make(self, codes: torch.Tensor, task: str, text_vectors=None, prefix_frames: int = 1):
        """``codes`` holds a whole clip; the loss covers only the unknown suffix."""
        sequences, masks = [], []
        for row in codes:
            ids = [self.layout.bos, self.layout.task_token(task)]
            if self.use_text and task == "t2v":
                ids.append(self.layout.text)
            if task == "i2v":
                prefix = row[: self.tpf]
            elif task == "future":
                prefix = row[: prefix_frames * self.tpf]
            else:
                prefix = row[:0]
            target = row[prefix.numel():]
            ids.extend(prefix.tolist())
            ids.append(self.layout.sep)
            supervised_from = len(ids)
            ids.extend(target.tolist())
            ids.append(self.layout.eos)
            sequences.append(ids)
            masks.append([False] * supervised_from + [True] * (target.numel() + 1))
        return {
            "input_ids": torch.tensor(sequences, dtype=torch.long),
            "target_mask": torch.tensor(masks, dtype=torch.bool),
            "text": text_vectors,
            "task": task,
        }


def make_prefix(layout: TokenLayout, task: str, codes=None, text_placeholder: bool = True) -> list:
    """Prefix id list used at inference time (no targets)."""
    ids = [layout.bos, layout.task_token(task)]
    if task == "t2v" and text_placeholder:
        ids.append(layout.text)
    if codes is not None and len(codes) > 0:
        ids.extend(list(codes))
    ids.append(layout.sep)
    return ids
