from sharp_data import *
from media import load,VQVAE,device
from model import Decoder
import torch as t,torch.nn as nn,torch.nn.functional as F
def features(frames,vq):
 a=np.stack([cv.resize(f,(64,64),interpolation=cv.INTER_AREA) for f in frames])
 return vq.encode(t.tensor(a[:,:,:,::-1].copy(),device=device).permute(0,3,1,2).float()/127.5-1).reshape(-1,64)
def flow(a,b):
 return cv.calcOpticalFlowFarneback(cv.cvtColor(a,6),cv.cvtColor(b,6),None,.5,4,21,4,7,1.4,0)
def small(x):
 return cv.resize(x,(256,144),interpolation=cv.INTER_AREA)
class Adapter(nn.Module):
 def __init__(self):
  super().__init__()
  self.read=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,48),nn.SiLU(),nn.Linear(48,16))
  self.head=nn.Sequential(nn.Conv2d(19,48,3,padding=1),nn.SiLU(),nn.Conv2d(48,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,2,1))
 def forward(self,h,last,mode):
  m=self.read(h).transpose(1,2).reshape(-1,16,8,8)
  a=F.interpolate(m,size=(18,32),mode='bilinear',align_corners=False)
  return self.head(t.cat([a,last,mode.expand(-1,1,18,32)],1))+last
def models():
 vq=load(VQVAE,'vqvae64.pt');m=load(lambda:Decoder('videopoet'),'videopoet.pt')
 m.head=nn.Identity()
 return vq,m,t.tensor(np.load('walking.npz')['text'],device=device).float().reshape(1,-1)
@t.no_grad()
def hidden(m,text,u,v,tag):
 s=v if tag==1 else t.cat([u,v],1)
 return m(F.pad(s,(1,0),value=512),text.expand(len(v),-1),tag)[:,-64:]
if __name__=='__main__':
 t.manual_seed(23)
 vq,m,text=models()
 dev=np.load(root/'dev.npy',mmap_mode='r')
 # Hold out all frames of the central pedestrian shot.
 clips=[dev[:155:3],dev[412::3],get('examples/Tokyo.mp4',0,115,3),get('pedestrians.avi',0,120,2)]
 xs=[];ys=[];hs=[];tags=[]
 for clip in clips:
  if len(clip)<6:continue
  a=[small(f) for f in clip]
  with t.no_grad():z=t.cat([features(a[i:i+24],vq) for i in range(0,len(a),24)])
  d=t.tensor(np.stack([cv.resize(flow(i,j),(32,18),interpolation=cv.INTER_AREA) for i,j in zip(a,a[1:])]),device=device).permute(0,3,1,2).clamp(-5,5)
  for tag in [1,2]:
   h=hidden(m,text,z[:-2],z[1:-1],tag)
   hs.append(h);xs.append(d[:-1] if tag==2 else t.zeros_like(d[:-1]));ys.append(d[1:]);tags.append(t.full((len(h),1,1,1),float(tag-1),device=device))
  print('frames',len(clip),flush=True)
 x,y,h,mode=map(t.cat,[xs,ys,hs,tags])
 net=Adapter().to(device);opt=t.optim.AdamW(net.parameters(),lr=.002)
 for i in range(801):
  idx=t.randint(len(x),(16,),device=device)
  pred=net(h[idx],x[idx],mode[idx])
  loss=F.smooth_l1_loss(pred,y[idx],beta=.15)
  opt.zero_grad();loss.backward();opt.step()
  if i%200==0:print(i,loss.item(),flush=True)
 t.save(net.state_dict(),root/'adapter.pt')
