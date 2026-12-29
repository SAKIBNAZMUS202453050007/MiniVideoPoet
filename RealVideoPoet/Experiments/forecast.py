import sys
sys.path.insert(0,'.')
from sharp_data import *
from pathlib import Path
import torch as t, torch.nn as nn,torch.nn.functional as F,json
from paint import run
sys.path.insert(0,'vendor')
import imageio_ffmpeg as ff
o=Path('Experiments')
t.manual_seed(37);t.set_num_threads(3)
def motion(a,b):
 return cv.calcOpticalFlowFarneback(a,b,None,.5,3,17,3,5,1.2,0)
def gray(f):return cv.cvtColor(cv.resize(f,(160,90),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
def inputs(g):
 return np.concatenate([motion(a,b) for a,b in zip(g,g[1:])]+[g[-1][:,:,None]/127.5-1],2).astype('f')
def tensor(a):return t.from_numpy(np.stack(a)).permute(0,3,1,2).contiguous()
xx=[];yy=[]
for file in ['examples/Tokyo.mp4','examples/Kobe.mp4','pedestrians.avi']:
 g=[gray(f) for f in get(file,0,150,1)]
 for j in range(4,len(g)-12,3):
  xx.append(inputs(g[j-4:j+1]))
  yy.append(np.concatenate([-motion(g[j+i],g[j])/i for i in (1,3,6,12)],2))
print('training',len(xx),flush=True)
x=tensor(xx);y=tensor(yy)
model=nn.Sequential(nn.Conv2d(9,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,32,3,padding=2,dilation=2),nn.SiLU(),nn.Conv2d(32,8,1)).cuda()
opt=t.optim.AdamW(model.parameters(),lr=.002)
for j in range(600):
 ix=t.randint(len(x),(12,));a,b=np.random.randint(0,58),np.random.randint(0,128)
 def patch(z):return z[ix,:,a:a+32,b:b+32].cuda()
 inp=patch(x);out=model(inp)+inp[:,6:8].repeat(1,4,1,1)
 loss=F.smooth_l1_loss(out,patch(y),beta=.12)
 opt.zero_grad();loss.backward();opt.step()
 if j%200==0:print(j,loss.item(),flush=True)
t.save(model.state_dict(),o/'forecast.pt')
cap=cv.VideoCapture('Kaggle_output/KobeWalk.mp4')
prefix=[cap.read()[1] for _ in range(36)]
inp=tensor([inputs([gray(f) for f in prefix[-5:]])]).cuda()
with t.no_grad():pred=(model(inp)+inp[:,6:8].repeat(1,4,1,1))[0].permute(1,2,0).cpu().numpy().reshape(90,160,4,2)
grid=np.stack(np.meshgrid(np.arange(1280),np.arange(720)),axis=-1).astype(np.float32)
last=prefix[-1]
assert last.shape[:2]==(720,1280)
forecast=[]
for i in range(1,13):
 knots=[1,3,6,12];k=next(k for k,n in enumerate(knots) if n>=i)
 u=(i-knots[k-1])/(knots[k]-knots[k-1])
 flow=(1-u)*pred[:,:,k-1]+u*pred[:,:,k]
 disp=cv.resize(cv.GaussianBlur(flow,(5,5),1.2),(1280,720),interpolation=cv.INTER_CUBIC)
 forecast.append(cv.remap(last,grid-8*i*disp,None,cv.INTER_LANCZOS4,borderMode=cv.BORDER_REFLECT_101))
def save(name,seq):
 w=ff.write_frames(str(o/name),(1280,720),fps=12,quality=9,macro_block_size=1,pix_fmt_in='bgr24');w.send(None)
 for a in seq:w.send(a.tobytes())
 w.close()
save('06_Forecast.mp4',prefix+forecast)
truth=[cap.read()[1] for _ in range(12)]
stats={key:[cv.PSNR(a,b) for a,b in zip(seq,truth)] for key,seq in [('repeat',[last]*12),('learned',forecast)]}
print({k:np.mean(v) for k,v in stats.items()},flush=True)
(o/'forecast.json').write_text(json.dumps(stats))
cv.imwrite(str(o/'compare.jpg'),np.hstack([cv.resize(f,(320,180)) for f in (last,forecast[-1],truth[-1])]))
run(str(o/'06_Forecast.mp4'),'07_ForecastPaint')
