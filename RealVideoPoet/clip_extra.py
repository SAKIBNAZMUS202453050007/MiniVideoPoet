"""Measure cosine similarity of prompts and four sampled frames per clip."""
import torch, numpy as np, json, hashlib
from pathlib import Path
from transformers import CLIPModel, CLIPConfig, CLIPTokenizer, CLIPImageProcessor
from PIL import Image
from torch.nn.functional import normalize
device="cuda" if torch.cuda.is_available() else "cpu"
name='openai/clip-vit-base-patch32'
tok=CLIPTokenizer.from_pretrained(name)
proc=CLIPImageProcessor.from_pretrained(name)
file=Path('verified_clip.bin')
if file.exists():
    assert hashlib.file_digest(file.open('rb'),'sha256').hexdigest()=='a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f'
    net=CLIPModel(CLIPConfig.from_pretrained(name))
    sd=torch.load(file,map_location='cpu',weights_only=True)
    missing,extra=net.load_state_dict(sd,strict=False)
    assert not missing and all('position_ids' in k for k in extra),(missing,extra)
else:
    net=CLIPModel.from_pretrained(name)
net.eval().to(device)
labels=json.loads(Path('text_prompts.json').read_text())
with torch.inference_mode():
    text=normalize(net.text_projection(net.text_model(**tok(labels,padding=True,return_tensors='pt').to(device)).pooler_output))
    result={}
    for k in ['real','gru','lstm']:
        frames=np.load(k+'_eval.npz')['frames'][:,[0,4,8,11]].reshape(-1,128,128,3)
        images=[]
        for batch in np.array_split(frames,27):
            pixels=proc(images=[Image.fromarray(x) for x in batch],return_tensors='pt')['pixel_values'].to(device)
            images.append(normalize(net.visual_projection(net.vision_model(pixel_values=pixels).pooler_output)))
        z=torch.cat(images).reshape(54,4,-1).mean(1)
        scores=z@text.T
        result[k]={'cosine':scores.diagonal().mean().item(),'rotated':scores.roll(1,1).diagonal().mean().item(),'per_class':scores.diagonal().tolist()}
        print(k,result[k]['cosine'],result[k]['rotated'])
    Path('SixModels/clip_scores.json').write_text(json.dumps(result,indent=2))
