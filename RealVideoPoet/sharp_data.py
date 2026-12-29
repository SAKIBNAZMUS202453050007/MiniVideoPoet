import cv2 as cv,numpy as np
from pathlib import Path
root=Path('Sharp')
def get(p,start,n,gap):
 c=cv.VideoCapture(p);c.set(1,start);out=[]
 for i in range(n*gap):
  if not c.grab():break
  if i%gap==0:
   f=c.retrieve()[1];out.append(cv.resize(f,(768,432),interpolation=cv.INTER_AREA))
 c.release();return np.stack(out)
if __name__=='__main__':
 x=get('examples/Kobe.mp4',0,385,1)
 print(x.shape,flush=True)
 np.save(root/'dev.npy',x)
 cv.imwrite(str(root/'dev.jpg'),np.vstack([np.hstack([cv.resize(x[i],(280,158)) for i in ids]) for ids in [[0,64,128],[180,220,260],[300,340,384]]]))

