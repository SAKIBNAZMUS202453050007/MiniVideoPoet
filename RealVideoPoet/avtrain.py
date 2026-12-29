"""Small causal AV model. Tokens 0..7 position, 8..15 pitch, 16..18 tasks."""
from model import *
from media import load
class AV(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(19,D)
        self.pos=nn.Embedding(32,D)
        self.net=nn.Sequential(Block(False),Block(False),nn.LayerNorm(D),nn.Linear(D,16))
    def forward(self,x):
        return self.net(self.emb(x)+self.pos.weight[:x.size(1)])

def pairs(task,n):
    t=torch.arange(12,device=device)
    a=torch.randint(8,(n,1),device=device)
    step=torch.randint(1,4,(n,1),device=device)
    pitch=(a+step*t)%8
    if task!=18: pitch=torch.randint(8,(n,12),device=device)
    pos=(pitch+torch.randint(8,(n,1),device=device))%8 if task==18 else pitch
    sound=pitch+8
    prefix,target={16:(sound,pos),17:(pos,sound),18:(torch.cat([pos[:,:1],sound[:,:4]],1),torch.stack([pos[:,1:],sound[:,1:]],2).flatten(1))}[task]
    return F.pad(prefix,(1,0),value=task),target

@torch.no_grad()
def predict(net,p,n):
    for _ in range(n):
        p=torch.cat([p,net(p)[:,-1].argmax(-1,keepdim=True)],1)
    return p[:,-n:]

if __name__=='__main__':
    torch.manual_seed(123)
    net=AV().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    for i in range(1500):
        p,y=pairs(16+i%3,64)
        logits=net(torch.cat([p,y[:,:-1]],1))[:,-y.size(1):]
        loss=F.cross_entropy(logits.transpose(1,2),y)
        opt.zero_grad();loss.backward();opt.step()
        if i%300==0: print(i,float(loss.detach()),flush=True)
    torch.save(net.state_dict(),'av.pt')
    stats={}
    for task in [16,17,18]:
        p,y=pairs(task,128)
        stats[str(task)]=(predict(net.eval(),p,y.size(1))==y).float().mean().item()
    print(stats,flush=True)
    Path('av_metrics.json').write_text(json.dumps(stats))
    x,_,split,_=data()
    x=x[split]
    m=load(lambda:Decoder('videopoet'),'videopoet.pt').train()
    opt=torch.optim.AdamW(m.parameters(),lr=.00015)
    for i in range(200):
        y=x[torch.randint(len(x),(8,),device=device),:4].flatten(1)
        logits=m(F.pad(y[:,:-1],(1,0),value=512),torch.zeros(8,512,device=device))
        loss=F.cross_entropy(logits.transpose(1,2),y)
        opt.zero_grad();loss.backward();opt.step()
    torch.save(m.state_dict(),'unconditional.pt')
    print('done')
