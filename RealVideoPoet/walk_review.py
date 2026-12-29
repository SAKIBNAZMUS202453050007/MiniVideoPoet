import cv2 as cv,numpy as np,sys,json
from pathlib import Path
sys.path.insert(0,'vendor')
import imageio_ffmpeg as ff
from skimage.metrics import structural_similarity
o=Path('WalkReview');o.mkdir(exist_ok=True)
def read(path):
 cap=cv.VideoCapture(path)
 return [cap.read()[1] for _ in range(61)]
frames=read('Kaggle_output/KobeWalk.mp4')
grid=np.stack(np.meshgrid(np.arange(1280),np.arange(720)),2).astype('f')
dis=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
def gray(a):return cv.cvtColor(a,6)
def warp(a,g):return cv.remap(a,g,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
def motion(a,b):
 f=dis.calc(gray(a),gray(b),None)
 loss=np.linalg.norm(f+warp(dis.calc(gray(b),gray(a),None),grid+f),axis=2)
 err=cv.absdiff(gray(a),warp(gray(b),grid+f))
 return f,(1/(1+loss*.25+err.astype('f')*.025)).astype('f')
def sample(a,m,t):
 f,conf=m
 g=grid-t*f
 for j in range(2):g=grid-t*warp(f,g)
 return cv.remap(a,g,None,cv.INTER_CUBIC,borderMode=cv.BORDER_REFLECT_101),warp(conf,g)
def interp(a,b,ab,ba,t):
 l,p=sample(a,ab,t);r,q=sample(b,ba,1-t)
 w=(t*q)**1.55/((t*q)**1.55+((1-t)*p)**1.55)
 return np.rint(l.astype('f')+(r.astype('f')-l)*w[:,:,None]).clip(0,255).astype('uint8')
def render(name,step,div,fps):
 w=ff.write_frames(str(o/name),(1280,720),fps=fps,quality=9,pix_fmt_in='bgr24',macro_block_size=1,output_params=['-preset','veryfast']);w.send(None)
 for i in range(0,60,step):
  a,b=frames[i],frames[i+step];ab=motion(a,b);ba=motion(b,a)
  w.send(a.tobytes())
  for j in range(1,div):w.send(interp(a,b,ab,ba,j/div).tobytes())
  if i%12==0:print(name,i,flush=True)
 w.send(frames[-1].tobytes());w.close()
if __name__=='__main__':
 render('Refined.mp4',4,4,12)
 render('Walk24.mp4',1,2,24)
