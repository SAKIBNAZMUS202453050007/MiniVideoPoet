"""Predict future displacement from two native frames. No future frames at inference."""
import cv2,torch,numpy as np,json
from torch import nn
import torch.nn.functional as F
from pathlib import Path
device='cuda' if torch.cuda.is_available() else 'cpu'
def model():
    return nn.Sequential(nn.PixelUnshuffle(2),nn.Conv2d(8,32,5,padding=2),nn.SiLU(),nn.Conv2d(32,48,3,padding=1),nn.SiLU(),nn.Conv2d(48,48,3,padding=2,dilation=2),nn.SiLU(),nn.Conv2d(48,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,8,3,padding=1),nn.PixelShuffle(2)).to(device)
def warp(x,f):
    h,w=x.shape[-2:]
    y,z=torch.meshgrid(torch.linspace(-1,1,h,device=device),torch.linspace(-1,1,w,device=device),indexing='ij')
    return F.grid_sample(x,torch.stack([z+2*f[:,0]/(w-1),y+2*f[:,1]/(h-1)],-1),padding_mode='border',align_corners=True)
def train():
    torch.manual_seed(7);rng=np.random.default_rng(7)
    v=cv2.VideoCapture('pedestrians.avi')
    x=np.stack([cv2.cvtColor(v.read()[1],cv2.COLOR_BGR2GRAY) for _ in range(600)])
    v.release()
    net=model();opt=torch.optim.AdamW(net.parameters(),lr=.001)
    print(device,flush=True)
    for i in range(1200):
        patches=[]
        for t in rng.integers(0,597,12):
            a=rng.integers(0,496,5);b=rng.integers(0,688,5)
            choices=[x[t:t+3,y:y+80,z:z+80] for y,z in zip(a,b)]
            patches.append(max(choices,key=lambda p:cv2.absdiff(p[0],p[1]).mean()))
        d=torch.tensor(np.stack(patches),device=device).float()/255
        if i%2:d=d.flip(-1)
        f=net(torch.stack([d[:,1]-.5,5*(d[:,1]-d[:,0])],1))
        pred=warp(d[:,1:2],f)
        weight=1+12*(d[:,1:2]-d[:,2:]).abs()
        loss=((pred-d[:,2:]).abs()*weight).mean()+.001*(f.diff(dim=2).abs().mean()+f.diff(dim=3).abs().mean())
        opt.zero_grad();loss.backward();opt.step()
        if i%200==199:print(i+1,loss.item(),flush=True);torch.save(net.state_dict(),'motion.pt')
if __name__=='__main__':train()
