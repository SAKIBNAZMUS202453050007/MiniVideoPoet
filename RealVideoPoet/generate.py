"""Local visual-token generation. No internet needed for the preset actions."""
import json,sys,subprocess,os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from model import Decoder,KINDS
from media import device,load,VQVAE,SuperRes,encode,read
from reference import TextLM
sys.path.insert(0,'vendor')
names=json.loads(Path('ucf128_info.json').read_text())['class_names']+['Walking']
prompts=json.loads(Path('text_prompts.json').read_text())+['people walking along a street']
def write(frames,out):
    import cv2
    Path(out).parent.mkdir(exist_ok=True,parents=True)
    try:
        import imageio_ffmpeg as ff
    except ImportError:
        w=cv2.VideoWriter(str(out),cv2.VideoWriter_fourcc(*"mp4v"),6,(128,128))
        if not w.isOpened(): raise RuntimeError("Install imageio-ffmpeg")
        for frame in frames: w.write(frame[:,:,::-1])
        w.release()
        return
    Path(out).parent.mkdir(exist_ok=True,parents=True)
    writer=ff.write_frames(str(out),(128,128),fps=6,codec='libx264',quality=9,ffmpeg_log_level='error')
    writer.send(None)
    for frame in frames: writer.send(frame.tobytes())
    writer.close()

def sample(logits,temp):
    val,ix=logits[:,-1,:512].float().topk(32)
    return ix.gather(1,torch.multinomial((val/temp).softmax(-1),1))

@torch.inference_mode()
def generate(kind,labels,mode='text',source=None,seed=37,temp=.9,prompt=""):
    torch.manual_seed(seed)
    b=len(labels)
    t=np.concatenate([np.load('text_emb.npy'),np.load('walking.npz')['text']])
    text=torch.tensor(t[labels],device=device).float()
    if kind=='unconditional': text.zero_()
    elif prompt.strip():
        from transformers import AutoTokenizer,T5EncoderModel
        tokenizer=AutoTokenizer.from_pretrained("t5-small")
        encoder=T5EncoderModel.from_pretrained("t5-small").eval()
        batch=tokenizer(prompt,return_tensors="pt",truncation=True,max_length=64)
        text=F.normalize(encoder(**batch).last_hidden_state.mean(1)).to(device)
    task=['text' ,'image','continue','inpaint'].index(mode)
    if task==3 and kind!='videopoet': raise ValueError('Select VideoPoet for inpainting')
    if kind=='reference' and 54 in labels: raise ValueError('Walking requires one of the four new models')
    start=torch.empty(b,0,dtype=torch.long,device=device)
    if task:
        if b!=1: raise ValueError('One source at a time')
        frames=read(source)
        n=[0,1,8 if kind=='reference' else 2,4][task]
        if len(frames)<n: raise ValueError(f'Need at least {n} frames')
        visible=frames[-n:].copy()
        if task==3: visible[:,:,32:]=0
        observed=torch.tensor(encode(visible),device=device).long()
        start=(observed[:,:,:4] if task==3 else observed).reshape(1,-1)
    if kind=='reference':
        state=torch.load('reference.pt',map_location='cpu',weights_only=True)
        args=state['args']
        m=TextLM(args['d'],args['layers'],args['heads'])
        m.load_state_dict(state['model'])
        m=m.eval().to(device)
        p=torch.tensor([[512,[520,515,514][task]]]*b,device=device)
        ids=torch.cat([p,start],1)
        logits,cache=m(ids,text=text if not task else None)
        out=[start]
        for i in range(1024-start.size(1)):
            tok=sample(logits,temp)
            out.append(tok)
            logits,cache=m(tok,caches=cache,offset=ids.shape[1]+i)
        codes=torch.cat(out,1).reshape(b,16,8,8)
    elif kind in ('gru','lstm'):
        from recurrent import Recurrent
        m=load(lambda:Recurrent(kind),kind+'.pt')
        codes=start
        while codes.size(1)<768:
            window=codes[:,-128:] if codes.size(1)>=256 else codes
            ids=F.pad(window,(1,0),value=512)
            state=None
            cond=m.text(text*12)[:,None,:]
            for _ in range(256-window.size(1)):
                prev=F.pad(ids,(64,0),value=512)[:,:ids.size(1)]
                first=0 if state is None else -1
                h=m.token(ids[:,first:])+m.token(prev[:,first:])+cond
                output,state=m.core(h,state)
                tok=sample(m.head(output[:,-1:]),temp)
                ids=torch.cat([ids,tok],1)
            codes=torch.cat([codes,ids[:,window.size(1)+1:]],1)
        codes=codes.reshape(b,-1,8,8)
    else:
        m=load(lambda:Decoder('videopoet' if kind=='unconditional' else kind),kind+'.pt')
        codes=start
        while codes.size(1)<768:
            window=codes[:,-128:] if codes.size(1)>=256 else codes
            tag=task if codes.size(1)<256 else 2
            ids=F.pad(window,(1,0),value=512)
            out=[]
            for _ in range(256-window.size(1)):
                tok=sample(m(ids,text,tag),temp)
                ids=torch.cat([ids,tok],1)
                out.append(tok)
            codes=torch.cat([codes,*out],1)
            if task==3:
                codes=torch.cat([codes[:,:128].reshape(b,4,8,4),codes[:,128:].reshape(b,4,8,4)],-1).flatten(1)
                break
        codes=codes.reshape(b,-1,8,8)
    vq=load(VQVAE,'vqvae64.pt')
    sr=load(SuperRes,'sr.pt')
    frames=[]
    for chunk in codes.flatten(0,1).split(16):
        lo=vq.decode_ids(chunk)
        hi=sr(lo,F.interpolate(lo,scale_factor=2,mode='bicubic',align_corners=False))
        frames.append(((hi+1)*127.5).clamp(0,255).byte().permute(0,2,3,1).cpu())
    pixels=torch.cat(frames).numpy().reshape(b,-1,128,128,3)
    if task==3:
        import cv2
        for i,frame in enumerate(visible):
            pixels[0,i,:,:64]=cv2.resize(frame,(128,128))[:,:64]
    return pixels

if __name__=='__main__':
    for k in sys.argv[1:] or KINDS+['reference']:
        labels=[names.index(s) for s in ('Basketball','IceDancing','Kayaking','PlayingCello')]
        for lab,frames in zip(labels,generate(k,labels)):
            write(frames,f'samples/{k}_{names[lab]}.mp4')
        print(k,'generated',flush=True)
