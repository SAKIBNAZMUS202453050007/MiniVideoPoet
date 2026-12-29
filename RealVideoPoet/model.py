import torch, math, json, numpy as np
from torch import nn
import torch.nn.functional as F
from pathlib import Path
from media import device
KINDS=['gpt','llama','multimodal','videopoet']
D=128
def data():
    a=np.load('codes64.npz')
    b=np.load('walking.npz')
    x=np.concatenate([a['codes'],b['codes']])
    y=np.r_[a['labels'],np.full(len(b['codes']),54)]
    split=np.r_[a['split'],np.arange(len(b['codes']))<39]
    txt=np.concatenate([np.load('text_emb.npy'),b['text']])
    return [torch.as_tensor(v,device=device) for v in (x.astype('int64').reshape(-1,16,64),y,split,txt.astype('float32'))]

class Block(nn.Module):
    def __init__(self,rotary):
        super().__init__()
        self.rotary=rotary
        norm=nn.RMSNorm if rotary else nn.LayerNorm
        self.a,self.b=norm(D),norm(D)
        self.qkv=nn.Linear(D,D*3,bias=False)
        self.out=nn.Linear(D,D)
        self.ff=nn.Linear(D,D*(6 if rotary else 3))
        self.down=nn.Linear(D*3,D)
        f=torch.outer(torch.arange(256),10000**(-torch.arange(16)/16))
        self.register_buffer('cos',f.cos())
        self.register_buffer('sin',f.sin())

    def rotate(self,x):
        a,b=x.chunk(2,-1)
        c,s=self.cos[:x.size(2)].to(x),self.sin[:x.size(2)].to(x)
        return torch.cat([a*c-b*s,a*s+b*c],-1)

    def forward(self,x):
        n,l,_=x.shape
        q,k,v=self.qkv(self.a(x)).reshape(n,l,3,4,32).permute(2,0,3,1,4)
        if self.rotary: q,k=self.rotate(q),self.rotate(k)
        z=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+self.out(z.transpose(1,2).reshape(n,l,D))
        h=self.ff(self.b(x))
        if self.rotary:
            a,b=h.chunk(2,-1)
            h=F.silu(a)*b
        else: h=F.gelu(h)
        return x+self.down(h)

class Decoder(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.token=nn.Embedding(513,D)
        self.pos=nn.Embedding(256,D) if kind!='llama' else None
        self.text=nn.Linear(512,D)
        self.layers=nn.Sequential(*[Block(kind=='llama') for _ in range(3)])
        self.head=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,512))
        if kind in KINDS[2:]:
            self.fuse=nn.Sequential(nn.Linear(2*D,D),nn.Sigmoid())
        if kind=='videopoet': self.task=nn.Embedding(4,D)
        self.token.weight.data.mul_(0.15)
        if self.pos is not None: self.pos.weight.data.mul_(0.05)

    def forward(self,ids,text,task=0):
        l=ids.shape[1]
        prev=F.pad(ids,(64,0),value=512)[:,:l]
        h=self.token(ids)+self.token(prev)
        if self.pos is not None: h=h+self.pos.weight[:l]
        t=self.text(text*12)[:,None,:]
        if hasattr(self,'fuse'): t=t*self.fuse(torch.cat([h,t.expand_as(h)],-1))
        if hasattr(self,'task'): h=h+self.task.weight[task]*0.1
        return self.head(self.layers(h+t))

def train(steps):
    x,y,split,text=data()
    print('training / held out',int(split.sum()),int((~split).sum()))
    train_ids=torch.where(split)[0]
    val=torch.where(~split)[0]
    for kind in KINDS:
        torch.manual_seed(37)
        m=Decoder(kind).to(device)
        opt=torch.optim.AdamW(m.parameters(),lr=.0008)
        gen=torch.Generator(device=device).manual_seed(21)
        hist=[]
        for i in range(steps):
            idx=train_ids[torch.randint(len(train_ids),(8,),device=device,generator=gen)]
            start=torch.randint(13,(8,1),device=device,generator=gen)
            target=x[idx[:,None],start+torch.arange(4,device=device)].flatten(1)
            task=(i%8 if i%8<4 else 0) if kind=='videopoet' else 0
            if task==3:
                grid=target.view(8,4,8,8)
                target=torch.cat([grid[:,:,:,:4].reshape(8,-1),grid[:,:,:,4:].reshape(8,-1)],1)
            ids=F.pad(target[:,:-1],(1,0),value=512)
            offset=[0,64,128,128][task]
            with torch.autocast('cuda',torch.bfloat16,enabled=device=='cuda'):
                pred=m(ids,text[y[idx]],task)
                loss=F.cross_entropy(pred[:,offset:].flatten(0,1),target[:,offset:].flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
            opt.step()
            if i%100==0 or i==steps-1:
                hist.append([i+1,loss.item()])
                print(kind,hist[-1],flush=True)
        m.eval()
        stats={}
        with torch.no_grad():
            for source,subset in [('ucf',val[y[val]!=54]),('walking',val[y[val]==54])]:
                total=correct=n=0
                for idx in subset.split(32):
                    target=x[idx,:4].flatten(1)
                    pred=m(F.pad(target[:,:-1],(1,0),value=512),text[y[idx]])
                    total+=F.cross_entropy(pred.transpose(1,2),target,reduction='sum').item()
                    correct+=(pred.argmax(-1)==target).sum().item()
                    n+=target.numel()
                stats[source]=dict(nll=total/n,accuracy=correct/n,clips=len(subset))
        print(kind,stats,flush=True)
        torch.save(m.state_dict(),kind+'.pt')
        Path(kind+'.json').write_text(json.dumps(dict(steps=steps,history=hist,validation=stats,params=sum(p.numel() for p in m.parameters())),indent=2))

if __name__=='__main__':
    import sys
    train(int(sys.argv[1]) if len(sys.argv)>1 else 1500)
