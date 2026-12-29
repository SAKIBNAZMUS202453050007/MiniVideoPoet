import cv2 as c,numpy as np,subprocess as sp,torch,sys
from harp_net import enhance,ff
net=enhance(None)
root='TrioLab/'
src=root+'Chamber_smooth_edit10.mp4'
dst=root+'Chamber_restored1080.mp4'
v=c.VideoCapture(src)
flow=c.DISOpticalFlow_create(c.DISOPTICAL_FLOW_PRESET_MEDIUM)
def gray(f):return c.cvtColor(f,c.COLOR_BGR2GRAY)
def align(f,t):
 h,w=t.shape[:2]
 g=np.indices((h,w),np.float32)[::-1].transpose(1,2,0)
 return c.remap(f,g+flow.calc(gray(t),gray(f),None),None,c.INTER_CUBIC,borderMode=c.BORDER_REFLECT)
@torch.inference_mode()
def sr(f):
 x=torch.from_numpy(f[:,:,::-1].copy()).cuda().half().permute(2,0,1)[None]/255
 y=net(x).clamp(0,1).mul(255).round().byte()[0].permute(1,2,0).cpu().numpy()[:,:,::-1]
 return c.resize(y,None,fx=.375,fy=.375,interpolation=c.INTER_AREA)
def resize(f):return c.resize(f,None,fx=1.5,fy=1.5,interpolation=c.INTER_LANCZOS4)
cap=c.VideoCapture(root+'Trio2_audio.mp4')
frames=[cap.read()[1][140:400,550:790].copy() for _ in range(61)]
cap.release()
def blend(a,b,w):return np.clip(a*(1-w)+b*w,0,255).astype('uint8')
def robust(t,a,b):
 median=np.median([align(a,t),t,align(b,t)],axis=0)
 return blend(t,median,.48)
def process(t):
 face=t[10:144,70:222]; hand=t[110:250,10:190]
 for f,box,center,axes,strength in [(face,(70,10),(78,65),(55,46),.86),(hand,(10,110),(73,70),(55,45),.69)]:
  z=sr(f)
  mask=np.zeros(f.shape[:2],np.float32)
  c.ellipse(mask,center,axes,0,0,360,1,-1)
  m=c.resize(c.GaussianBlur(mask,(31,31),7),z.shape[1::-1])[:,:,None]*strength
  x,y=[i*3//2 for i in box]
  yield x,y,z,m
def middle(a,b):
 t=c.addWeighted(a,.5,b,.5,0)
 g=np.indices(t.shape[:2],np.float32)[::-1].transpose(1,2,0)
 def warp(x,y):return c.remap(x,g+.5*flow.calc(gray(y),gray(x),None),None,c.INTER_CUBIC,borderMode=c.BORDER_REFLECT)
 l,r=warp(a,b),warp(b,a)
 mid=c.addWeighted(l,.5,r,.5,0)
 bad=c.GaussianBlur(gray(c.absdiff(l,r)),(7,7),0)>18
 mid[bad]=l[bad]
 return mid
if __name__=='__main__':
 layers=[]
 for i,t in enumerate(frames):
  f=robust(t,frames[max(i-1,0)],frames[min(60,i+1)])
  layers.append(list(process(f)))
  if i%10==0:print(i,flush=True)
 p=sp.Popen([ff.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-r','24','-i','-','-i',src,'-map','0:v','-map','1:a','-c:a','copy','-c:v','libx264','-crf','14','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',dst],stdin=sp.PIPE)
 for k in range(240):
  ok,f=v.read();assert ok
  out=resize(f)
  if k>=120:
   i=(k-120)//2
   for j,(x,y,z,m) in enumerate(layers[i]):
    if k%2:z=middle(z,layers[i+1][j][2])
    patch=out[210+y:210+y+len(z),825+x:825+x+z.shape[1]]
    patch[:]=blend(patch,z,m)
  p.stdin.write(out.tobytes())
 p.stdin.close();assert p.wait()==0
