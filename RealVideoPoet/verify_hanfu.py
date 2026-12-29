import cv2 as cv,numpy as np,sys,zipfile,shutil,json,subprocess
from pathlib import Path
sys.path.insert(0,'vendor')
import imageio_ffmpeg as ff
d=Path('HanfuVerified');d.mkdir(exist_ok=True)
z=zipfile.ZipFile(Path.home()/'Downloads/HanfuOutputs.zip')
assert z.testzip() is None
for name in ['Garden0.mp4','Garden1.mp4','Garden10.mp4','Garden_Watercolor.mp4','GardenAnchor.png']:
 p=d/name
 if not p.exists():
  with z.open(name) as src,p.open('xb') as dst:shutil.copyfileobj(src,dst)
 assert p.read_bytes()==z.read(name)
 if name.endswith('png'):continue
 v=cv.VideoCapture(str(p));n=0;tiles=[];diff=[]
 while True:
  ok,f=v.read()
  if not ok:break
  assert f.shape==(720,1280,3)
  if n:diff.append(float(cv.absdiff(prev,f).mean()))
  if n in [0,30,59,60,61,119]:tiles.append(cv.resize(f,(320,180)))
  prev=f;n+=1
 assert n==(61 if name in ('Garden0.mp4','Garden1.mp4') else 120) and v.get(5)==12
 print(name,n,n/12,min(diff),np.median(diff),diff[59:62],flush=True)
 if n==120:cv.imwrite(str(p.with_suffix('.jpg')),np.vstack([np.hstack(tiles[:3]),np.hstack(tiles[3:])]))
 v.release()
