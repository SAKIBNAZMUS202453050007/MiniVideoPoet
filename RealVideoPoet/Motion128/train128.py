# A 16 x 16 grid with three 8-level scalar channels. 512 possible codes.
class Motion128(nn.Module):
 def __init__(self):
  super().__init__()
  self.enc=nn.Sequential(nn.Conv2d(6,32,4,2,1),nn.SiLU(),nn.Conv2d(32,48,4,2,1),nn.SiLU(),nn.Conv2d(48,64,4,2,1),nn.SiLU(),nn.Conv2d(64,3,1))
  self.stem=nn.Linear(3,96)
  self.pos=nn.Parameter(torch.randn(1,256,96)*.02)
  self.tr=nn.TransformerEncoder(nn.TransformerEncoderLayer(96,4,192,.05,batch_first=True,activation='gelu'),3)
  self.head=nn.Sequential(nn.Conv2d(96,64,3,padding=1),nn.SiLU(),nn.Conv2d(64,5,3,padding=1))
  nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
  g=torch.linspace(-1,1,128)
  self.register_buffer('grid',torch.stack(torch.meshgrid(g,g,indexing='xy'),-1)[None])
 def forward(self,x):
  prev,last=x[:,0],x[:,1]
  z=self.enc(torch.cat([last,last-prev],1)).tanh()
  q=z+(((z+1)*3.5).round()/3.5-1-z).detach()
  h=self.tr(self.stem(q.flatten(2).transpose(1,2))+self.pos)
  p=F.interpolate(self.head(h.transpose(1,2).reshape(-1,96,16,16)),size=128,mode='bilinear',align_corners=False)
  grid=self.grid+.20*torch.tanh(p[:,:2]).permute(0,2,3,1)
  return (F.grid_sample(last,grid,padding_mode='border',align_corners=True)+.1*p[:,2:].tanh()).clamp(0,1)
net=Motion128().cuda()
opt=torch.optim.AdamW(net.parameters(),lr=.0004)
steps=2000
schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
def loss(a,b):
 return (a-b).abs().mean()+.2*sum((a.diff(dim=d)-b.diff(dim=d)).abs().mean() for d in [2,3])
@torch.no_grad()
def validate():
 net.eval()
 out=[]
 for x in data[:nv].split(16):
  x=x[:,:3].float()/255
  p=net(x[:,:2]);y=x[:,2]
  out.append([len(x),loss(p,y).item(),*((-10*(a-y).square().mean((1,2,3)).clamp_min(1e-10).log10()).mean().item() for a in [x[:,1],p])])
 net.train()
 return np.average(np.array(out)[:,1:],axis=0,weights=np.array(out)[:,0])
hist=[];best=1e9;running=[]
for step in range(1,steps+1):
 i=torch.randint(nv,len(data),(16,),device=device)
 j=torch.randint(0,10,(16,1),device=device)
 x=data[i[:,None],j+torch.arange(3,device=device)].float()/255
 if random.random()<.5:x=x.flip(-1)
 p=net(x[:,:2]);err=loss(p,x[:,2])
 opt.zero_grad(set_to_none=True);err.backward();nn.utils.clip_grad_norm_(net.parameters(),1);opt.step();schedule.step()
 running.append(err.item())
 if step==1 or step%100==0 or step==steps:
  val,base,score=validate()
  hist.append([step,np.mean(running),val,base,score]);running=[]
  print('Step %d | train %.5f | val %.5f | repeat %.2f | forecast %.2f'%tuple(hist[-1]),flush=True)
  if val<best:
   best=val;torch.save(dict(model=net.state_dict(),step=step),'motion128.pt')
  np.savetxt('history.csv',hist,delimiter=',',header='step,train,val,repeat_psnr,pred_psnr',comments='')
