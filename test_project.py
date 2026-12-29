"""Regression checks for the tokenizer, model causality and data splits."""
import unittest
from pathlib import Path
import torch
from src.models.ar import VideoPoetAR
from src.models.vq import VectorQuantizer
from src.data import PackedClips
from compare import MODELS

class Checks(unittest.TestCase):
    def test_quantizer(self):
        layer = VectorQuantizer(7,4,0.25,0.99).eval()
        x = torch.randn(2,4,2,2,2,requires_grad=True)
        out = layer(x)
        flat = x.permute(0,2,3,4,1).reshape(-1,4)
        expected = torch.cdist(flat, layer.codebook).argmin(1)
        self.assertTrue(torch.equal(out["indices"].flatten(),expected))
        self.assertTrue(torch.allclose(out["z_q"].permute(0,2,3,4,1).reshape(-1,4),layer.codebook[expected],atol=1e-6))
        out["z_q"].sum().backward()
        self.assertTrue(x.grad.eq(1).all())

    def test_causal(self):
        for name in MODELS:
            model = VideoPoetAR(72,32,2,4,96,architecture=name,broadcast_text=True,text_token_id=67).eval()
            a = torch.tensor([[64,71,67,65,4,9,10]])
            b = a.clone()
            b[0,-1] = 12
            t = torch.randn(1,384)
            self.assertTrue(torch.allclose(model(a,t)[:,:-1],model(b,t)[:,:-1],atol=1e-6),name)
            self.assertFalse(torch.allclose(model(a,t),model(a,-t)),name)

    def test_splits(self):
        train,val = [PackedClips(Path("clips") / (split+".npz")) for split in ("train","val")]
        self.assertEqual((len(train),len(val)),(960,96))
        self.assertTrue(set(val.captions)<=set(train.captions))
        self.assertTrue(set(x.numpy().tobytes() for x in train.frames).isdisjoint(x.numpy().tobytes() for x in val.frames))

if __name__ == "__main__":
    unittest.main()
