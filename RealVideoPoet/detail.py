"""Learn single-image displacement and masked RGB reconstruction from native street crops."""
import cv2, torch,numpy as np
from motion import device,nn,F,warp
def make():
    return nn.Sequential(nn.PixelUnshuffle(2),nn.Conv2d(16,48,5,padding=2),nn.SiLU(),
        *[layer for d in [1,2,4,2,1] for layer in (nn.Conv2d(48,48,3,padding=d,dilation=d),nn.SiLU())],
        nn.Conv2d(48,20,3,padding=1),nn.PixelShuffle(2)).to(device)
def train():
    torch.manual_seed(71);rng=np.random.default_rng(71)
    v=cv2.VideoCapture('pedestrians.avi')
    x=[v.read()[1] for _ in range(600)];v.release()
    m=make();opt=torch.optim.AdamW(m.parameters(),lr=.0008)
    for i in range(1800):
        crops=[]
        for t in rng.integers(0,597,8):
            def patch():
                y,z=rng.integers([0,0],[480,672])
                return x[t][y:y+96,z:z+96],x[t+2][y:y+96,z:z+96]
            crops.append(max([patch() for _ in range(6)],key=lambda ab:cv2.absdiff(*ab).mean()))
        d=torch.tensor(np.array(crops),device=device).float().permute(0,1,4,2,3)/255
        a,b=d.unbind(1)
        mask=torch.zeros_like(a[:,:1])
        y,z=rng.integers(10,60,2)
        mask[:4,:,y:y+24,z:z+24]=1
        o=m(torch.cat([(a-.5)*(1-mask),mask],1))
        f=o[4:,3:]
        p=warp(a[4:],f)
        loss=((p-b[4:]).abs()*(1+10*(a[4:]-b[4:]).abs())).mean()+.001*(f.diff(dim=2).abs().mean()+f.diff(dim=3).abs().mean())
        loss+=((o[:4,:3]+.5-a[:4]).abs()*mask[:4]).mean()*8
        opt.zero_grad();loss.backward();opt.step()
        if i%300==299:
            print(i+1,loss.item(),flush=True)
            torch.save(m.state_dict(),'detail.pt')
if __name__=='__main__':train()

@torch.inference_mode()
def apply_detail(src,path,mode):
    from predict_motion import save,stable_frames
    from pathlib import Path
    net=make()
    net.load_state_dict(torch.load('detail.pt',map_location=device,weights_only=True))
    net.eval()
    if mode=='image':
        im=cv2.imread(str(src))
        if im is None:raise ValueError('Choose a still photo')
        frames=[im];fps=10
    else:
        v=cv2.VideoCapture(str(src));fps=v.get(5) or 10
        frames=[]
        for _ in range(16):
            ok,im=v.read()
            if not ok:break
            frames.append(im)
        v.release()
        if not frames:raise ValueError('Choose a video')
    result=[]
    for im in frames:
        h,w=im.shape[:2];r=min(1,960/max(h,w))
        w,h=int(w*r)//2*2,int(h*r)//2*2
        if min(h,w)<48:raise ValueError('Too small')
        im=cv2.resize(im,(w,h))
        mask=np.zeros((h,w,1),np.float32)
        if mode=='inpaint':mask[h//2-12:h//2+12,w//2-12:w//2+12]=1
        x=np.concatenate([((im.astype(np.float32)/255)-.5)*(1-mask),mask],2)
        y=net(torch.tensor(x,device=device).permute(2,0,1)[None])[0].permute(1,2,0).cpu().numpy()
        if mode=='image':
            result=[im]+stable_frames(im,y[:,:,3:]*.5,10)
        else:
            im[mask[:,:,0]>0]=np.clip((y[:,:,:3][mask[:,:,0]>0]+.5)*255,0,255).astype(np.uint8)
            result.append(im)
    save(result,path,fps)
