from Experiments.paint import *
import json
root=Path('StyleStudy');root.mkdir(exist_ok=True)
def small(x):return cv.resize(x,(640,360),interpolation=cv.INTER_AREA)
def gray(x):return cv.cvtColor(x,6)
grid=np.stack(np.meshgrid(np.arange(640),np.arange(360)),2).astype('float32')
dis=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
def warp(x,g):return cv.remap(x,g,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
def run2(src,name,start):
 v=cv.VideoCapture(src);n=int(v.get(7));fps=v.get(5)
 w=ff.write_frames(str(root/(name+'.mp4')),(1280,720),fps=fps,quality=9,macro_block_size=1,pix_fmt_in='bgr24');w.send(None)
 data=[]
 for i in range(n):
  ok,f=v.read();assert ok
  f=cv.resize(f,(1280,720));s=small(f);y=gray(s)
  a=paint(cv.resize(f,(768,432),interpolation=cv.INTER_AREA))
  b=cv.addWeighted(f,.38,cv.resize(a,(1280,720),interpolation=cv.INTER_CUBIC),.62,0)
  r=b.astype('f')-f
  if i:
   g=grid+dis.calc(y,yp,None)
   err=cv.absdiff(s,warp(sp,g)).mean(2).astype('f')
   alpha=cv.resize(.65*np.exp(-err/14),(1280,720))[:,:,None]
   prev=warp(rp,cv.resize(g,(1280,720))*2+.5)
   r+=alpha*(prev-r)
  c=np.clip(np.rint(f+r),0,255).astype('uint8')
  if i>=start:
   h=grid+cv.calcOpticalFlowFarneback(y,yp,None,.5,4,19,4,7,1.5,0)
   mask=cv.absdiff(s,warp(sp,h)).mean(2)<12
   def metric(x,z):
    delta=cv.absdiff(small(x),warp(small(z),h))
    return [float(delta[mask].mean()),float(cv.absdiff(f,x).mean()),float(cv.Laplacian(gray(x),cv.CV_32F).var())]
   data.append([i,*metric(b,bp),*metric(c,cp)])
  sp,yp,rp,bp,cp=s,y,r,b,c
  w.send(c.tobytes())
  if i==(n//2 if start==1 else n-1):
   cv.imwrite(str(root/(name+'.jpg')),np.vstack([cv.resize(q,(512,288),interpolation=cv.INTER_AREA) for q in (f,b,c)]))
 w.close();v.release()
 print(name,n,fps,np.mean(data,0),flush=True)
 (root/(name+'.json')).write_text(json.dumps(data))
run2('Kaggle_output/KobeWalk.mp4','Kobe',1)
run2('Experiments/06_Forecast.mp4','Chain',36)
