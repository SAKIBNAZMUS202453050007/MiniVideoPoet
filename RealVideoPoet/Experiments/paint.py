import torch as t,torch.nn.functional as F,io,zipfile,sys,cv2 as cv,numpy as np
from pathlib import Path
sys.path.insert(0,'vendor')
import imageio_ffmpeg as ff
o=Path('Experiments')
dev='cuda'
d=t.load(io.BytesIO(zipfile.ZipFile(o/'saved_models.zip').read('saved_models/rain_princess.pth')),weights_only=True,map_location=dev)
def layer(x,name,norm=None,stride=1):
 w=d[name+'.conv2d.weight'];p=w.shape[-1]//2
 x=F.conv2d(F.pad(x,(p,)*4,mode='reflect'),w,d[name+'.conv2d.bias'],stride)
 if norm:x=F.instance_norm(x,weight=d[norm+'.weight'],bias=d[norm+'.bias'])
 return x
@t.inference_mode()
def paint(a):
 x=t.as_tensor(a[:,:,::-1].copy(),device=dev).float().permute(2,0,1)[None]
 for i in '123':x=F.relu(layer(x,'conv'+i,'in'+i,1 if i=='1' else 2))
 for i in '12345':
  r='res'+i+'.'
  x=x+layer(F.relu(layer(x,r+'conv1',r+'in1')),r+'conv2',r+'in2')
 for i in '12':x=F.relu(layer(F.interpolate(x,scale_factor=2),'deconv'+i,'in'+str(int(i)+3)))
 return layer(x,'deconv3')[0].permute(1,2,0).clamp(0,255).byte().cpu().numpy()[:,:,::-1].copy()
def run(file,name):
 v=cv.VideoCapture(file);fps=v.get(5);n=int(v.get(7))
 w=ff.write_frames(str(o/(name+'.mp4')),(1280,720),fps=fps,quality=9,macro_block_size=1,pix_fmt_in='bgr24');w.send(None)
 for i in range(n):
  ok,f=v.read();assert ok
  f=cv.resize(f,(1280,720));a=paint(cv.resize(f,(768,432),interpolation=cv.INTER_AREA))
  b=cv.addWeighted(f,.38,cv.resize(a,(1280,720),interpolation=cv.INTER_CUBIC),.62,0)
  w.send(b.tobytes())
  if i==n//2:cv.imwrite(str(o/(name+'.jpg')),cv.resize(b,(512,288)))
 w.close();print(name,n,flush=True)
if __name__=='__main__':run('Kaggle_output/KobeWalk.mp4','04_KobePaint')
