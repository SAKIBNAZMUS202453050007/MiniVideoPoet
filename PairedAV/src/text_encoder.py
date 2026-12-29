import torch
import torch.nn.functional as F

try:
    from transformers import T5EncoderModel, T5Tokenizer
    _HAS_T5 = True
except Exception:  # pragma: no cover
    _HAS_T5 = False


class TextEncoder:
    """Wraps a frozen T5 sentence encoder. Falls back to a deterministic
    zero vector if transformers is unavailable, so smoke tests still run.
    The encoder can live on a separate (e.g. CPU) device to save GPU VRAM.

    Conditioning vector is the concatenation of masked mean-pooled and
    max-pooled token states, which gives the AR both the average sentence
    semantics and the strongest token signal.
    """

    def __init__(self, model_name, device, dim=384, encode_device=None):
        self.device = device
        self.encode_device = encode_device or device
        self.base_dim = dim
        self.dim = dim
        self.kind = "none"
        self.tokenizer = None
        self.model = None
        if _HAS_T5 and model_name:
            try:
                self.tokenizer = T5Tokenizer.from_pretrained(model_name)
                self.model = T5EncoderModel.from_pretrained(model_name).to(self.encode_device)
                self.model.eval()
                self.base_dim = self.model.config.d_model
                self.dim = self.base_dim * 2  # mean-pool ++ max-pool
                self.kind = model_name
            except Exception:
                self.model = None
                self.dim = self.base_dim * 2

    @torch.no_grad()
    def encode(self, captions):
        if self.model is None:
            return torch.zeros(len(captions), self.dim, device=self.device)
        enc = self.tokenizer(
            captions, return_tensors="pt", padding=True, truncation=True
        ).to(self.encode_device)
        h = self.model(**enc).last_hidden_state  # (B, L, D)
        mask = enc["attention_mask"].unsqueeze(-1).to(h.dtype)  # (B, L, 1)

        masked_mean = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

        h_masked = h.masked_fill(mask == 0, float("-inf"))
        masked_max, _ = h_masked.max(dim=1)
        # Padded-only rows should not carry NaN; fall back to mean there.
        masked_max = torch.where(torch.isnan(masked_max), masked_mean, masked_max)

        text_vec = torch.cat([masked_mean, masked_max], dim=-1)
        return text_vec.to(self.device)
