"""Frozen text encoder standing in for the paper's T5-XL text embeddings.

If ``transformers`` or the weights are unavailable the encoder falls back to a
deterministic hashed bag-of-words vector, so the pipeline still runs and the
text slot is still exercised.
"""
import hashlib

import torch

_WARNED = False


class TextEncoder:
    def __init__(self, model_name: str, device=None):
        self.device = device or torch.device("cpu")
        self.kind = "hash"
        self.dim = 384
        self.cache = {}
        self.tokenizer = None
        self.model = None
        if model_name == "t5-small":
            from transformers import T5EncoderModel, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = T5EncoderModel.from_pretrained(model_name).eval().to(self.device)
            self.dim = self.model.config.d_model
            self.kind = model_name
            return
        try:
            from transformers import AutoModel, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name).eval().to(self.device)
            self.dim = int(self.model.config.hidden_size)
            self.kind = "transformer"
        except Exception as error:  # pragma: no cover - depends on environment
            global _WARNED
            if not _WARNED:
                print(f"[text] falling back to hashed embeddings ({type(error).__name__}: {error})")
                _WARNED = True

    @property
    def weights(self):
        return [p for p in (self.model.parameters() if self.model is not None else [])]

    def _hash_embed(self, text: str) -> torch.Tensor:
        vector = torch.zeros(self.dim)
        for word in text.lower().split():
            digest = hashlib.md5(word.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = vector.norm()
        return vector / norm if norm > 0 else vector

    @torch.no_grad()
    def encode(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        missing = [t for t in texts if t not in self.cache]
        if missing:
            if self.kind == "transformer":
                batch = self.tokenizer(
                    missing, padding=True, truncation=True, max_length=64, return_tensors="pt"
                ).to(self.device)
                hidden = self.model(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
                pooled = torch.nn.functional.normalize(pooled, dim=-1)
                for text, vector in zip(missing, pooled):
                    self.cache[text] = vector.detach().cpu()
            else:
                for text in missing:
                    self.cache[text] = self._hash_embed(text)
        return torch.stack([self.cache[t] for t in texts]).to(self.device)
