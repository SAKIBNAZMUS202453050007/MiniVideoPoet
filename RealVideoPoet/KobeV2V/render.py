"""Kobe night relighting and weather transfer. Run with python KobeV2V/render.py."""
from pathlib import Path
import numpy as np,cv2 as c,subprocess as sp,sys,json
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'vendor'))
import imageio_ffmpeg as ff
src=D.parent/'Kaggle_output/KobeWalk.mp4'
exe=ff.get_ffmpeg_exe()
cap=c.VideoCapture(str(src))
W,H,N=1280,720,61
assert cap.get(7)==N and cap.get(5)==12
Y,X=np.indices((H,W),dtype=np.float32)
def smooth(x):
 x=np.clip(x,0,1);return x*x*(3-2*x)
def fields(t):
 u=[0,1.25,2.5,3.75,5]
 f=np.zeros_like(X);sil=np.zeros_like(X)
 for xs,ys in [([392,408,440,450,455],[152,161,154,156,165]),([870,900,925,920,910],[124,115,112,129,145])]:
  x=np.interp(t,u,xs);y=np.interp(t,u,ys)
  r=((X-x)/114)**2+((Y-y)/127)**2
  f=np.maximum(f,smooth((1.9-r)/1.35))
  body=((X-x)/(165+0.06*Y))**2+((Y-y-467)/425)**2
  sil=np.maximum(sil,np.maximum(smooth((1.45-body)/.65),smooth((2-r)/.9)))
 return f.astype('f'),sil.astype('f')
def grade(img,face,sil):
 rgb=img.astype('f')/255
 b,g,r=c.split(rgb)
 l=.114*b+.587*g+.299*r
 gold=smooth((r-b-.045)*6)*smooth((r-.50)*3.5)
 lights=smooth((l-.68)*3.9)
 keep=np.maximum(gold*.85,lights)
 shade=1-.31*(1-keep)-.055*smooth((X-480)/670)
 cool=(1-keep)*(.6+.4*(1-l))
 toned=c.merge([b*shade*1.19+.135*cool,g*shade*1.02+.033*cool,r*shade*.90])
 toned[:,:,2]+=keep*.09*r
 weight=np.maximum(face*.97,sil*.58)[:,:,None]
 a=rgb*weight+toned*(1-weight)
 halo=c.GaussianBlur(c.resize(lights,(320,180)),(0,0),3)
 a+=c.resize(halo,(W,H))[:,:,None]*np.array([.033,.061,.09],'f')*(1-face[:,:,None])
 return np.clip((a*255+.5),0,255).astype('uint8')
rng=np.random.default_rng(46)
# Particles in camera space. World positions persist across frames.
z=rng.uniform(1,11,1150)
x0=rng.uniform(-.96,.96,len(z))*z
y0=rng.uniform(-.62,.62,len(z))*z
phase=rng.uniform(0,6.283,len(z))
speed=rng.uniform(.44,.99,len(z))
size=rng.uniform(.004,.013,len(z))
def snow(a,t,face,sil):
 w=np.zeros((H,W),'f')
 x=x0-.21*t+.088*np.sin(2.4*t+phase)+.065*np.sin(t*3)
 y=(y0+speed*t+.57*z)%(1.14*z)-.57*z
 u=640+876*x/z;v=360+876*y/z
 for j in np.where((u>1)&(u<W-2)&(v>1)&(v<H-2))[0]:
  px,py=round(u[j]),round(v[j])
  occl=(1-.97*face[py,px])*(1-sil[py,px] if z[j]>3.2 else 1)
  if occl<.05: continue
  rad=size[j]*720/z[j];blur=.5+max(0,3.5-z[j])*1.6
  sx=.45+rad*.5+blur*.57;sy=sx+speed[j]*1.7/z[j]
  length=int(3*sy+2)
  l=max(0,px-length);r=min(W,px+length+1);h=max(0,py-length);k=min(H,py+length+1)
  dy=Y[h:k,l:r]-v[j];dx=X[h:k,l:r]-u[j]+.24*dy
  w[h:k,l:r]+=np.exp(-.5*((dx/sx)**2+(dy/sy)**2))*(.66*occl/(1+blur*.48))
 w=np.minimum(.82,w)[:,:,None]
 return np.rint(a*(1-w)+w*np.array([255,247,234],'f')).astype('uint8')
def writer(name):
 return sp.Popen([exe,'-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1280x720','-r','12','-i','-','-i',str(src),'-map','0:v','-map','1:a?','-c:a','copy','-c:v','libx264','-threads','3','-preset','fast','-crf','14','-pix_fmt','yuv420p','-movflags','+faststart',str(D/name)],stdin=sp.PIPE)
if __name__=='__main__':
 names=['BlueHour.mp4','WinterWalk.mp4']
 pipes=[writer(n) for n in names]
 for i in range(N):
  ok,img=cap.read();assert ok
  t=i/12;face,sil=fields(t)
  a=grade(img,face,sil);b=snow(a,t,face,sil)
  for p,f in zip(pipes,[a,b]):p.stdin.write(f.tobytes())
 for p in pipes:p.stdin.close();assert p.wait()==0
 cap.release()
