import cv2 as cv, torch, numpy as np, random, json, time, math, csv
from pathlib import Path
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from IPython.display import display,Video,Image
seed=2026
random.seed(seed);torch.manual_seed(seed);np.random.seed(seed)
assert torch.cuda.is_available(), 'Select GPU first'
device='cuda'
print(torch.cuda.get_device_name(),torch.cuda.device_count(),flush=True)
cv.setNumThreads(1)
def paths(root):
 return sorted(p for p in Path(root).rglob('*') if p.suffix.lower() in ['.mp4','.avi','.webm','.mov','.mkv'])
files=paths('/kaggle/input')
if not files:
 import kagglehub
 files=paths(kagglehub.dataset_download('chinmaybhangale/msvd-dataset'))
print('Video files',len(files),flush=True)
random.shuffle(files)
clips=[];names=[];sources=set()
for path in files:
 group=path.stem.rsplit('_',2)[0]
 if group in sources:continue
 v=cv.VideoCapture(str(path));frames=[]
 for i in range(23):
  if not v.grab():break
  if i%2==0:
   ok,f=v.retrieve()
   if not ok:break
   h,w=f.shape[:2];n=min(h,w)
   frames.append(cv.resize(f[(h-n)//2:(h+n)//2,(w-n)//2:(w+n)//2],(128,128),interpolation=cv.INTER_AREA)[:,:,::-1])
 v.release()
 if len(frames)==12:
  clips.append(np.stack(frames));names.append(path.name);sources.add(group)
  if len(clips)%128==0:print('Loaded',len(clips),flush=True)
 if len(clips)==1024:break
assert len(clips)>=40, 'Attach extracted MSVD video folder'
nv=min(96,len(clips)//5)
data=torch.tensor(np.stack(clips),device=device).permute(0,1,4,2,3)
del clips
Path('split.json').write_text(json.dumps(dict(validation=names[:nv],training=names[nv:])))
print(len(data)-nv,'train',nv,'validation',flush=True)
