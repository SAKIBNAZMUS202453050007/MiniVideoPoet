"""Validation with fixed captions and visual prefixes, plus sampled GIFs."""
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from compare import MODELS
from src.models.ar import TASKS, TaskBatcher
from src.inference import Pipeline
from src.utils import get_device, save_video_gif

@torch.no_grad()
def evaluate(name):
    root = Path("runs") / name
    cfg = torch.load(root/"ar_last.pt", map_location="cpu")["config"]
    device = get_device()
    pipe = Pipeline(cfg, root, device)
    cache = torch.load(root/"codes_val.pt")
    codes = cache["tokens"].long()
    batcher = TaskBatcher(pipe.layout, pipe.tokens_per_frame, pipe.tokens_per_clip, True)
    results = {"parameters": sum(p.numel() for p in pipe.model.parameters())}
    prompts = [p["caption"] for p in json.loads(Path("runs/prompts.json").read_text())["prompts"]]
    for task in TASKS:
        prefix = {"i2v":1, "future":2}.get(task,0)
        text = pipe.text_encoder.encode(cache["captions"]) if task=="t2v" else None
        batch = batcher.make(codes,task,text,prefix)
        ids = batch["input_ids"].to(device)
        mask = batch["target_mask"][:,1:].to(device) & (ids[:,1:] < pipe.codebook_size)
        scores = pipe.model(ids,text)[:,:-1][mask]
        labels = ids[:,1:][mask]
        loss = F.cross_entropy(scores, labels, reduction="none").reshape(len(ids),-1)
        results[task] = dict(nll=loss.mean().item(), accuracy=(scores.argmax(-1)==labels).float().mean().item(),
                             by_source=dict(zip(cfg["data"]["sources"],[part.mean().item() for part in loss.chunk(4)])))
        if task == "t2v":
            swapped = pipe.model(ids, text.roll(24,0))[:,:-1][mask]
            results[task]["rotated_caption_nll"] = F.cross_entropy(swapped,labels).item()
        context = codes[::24,:prefix*pipe.tokens_per_frame] if prefix else None
        samples = pipe.generate(task,prefix_codes=context,captions=prompts,num_samples=len(prompts) if task=="t2v" else 4,
                                      seed=1337,temperature=0.85,top_k=8)
        clips = pipe.decode_codes(samples)
        save_video_gif(F.interpolate(clips,scale_factor=(1,4,4)),str(root/f"{task}.gif"))
    print(name,results)
    return results

if __name__=="__main__":
    report = {name:evaluate(name) for name in MODELS}
    Path("runs/metrics.json").write_text(json.dumps(report,indent=2))
