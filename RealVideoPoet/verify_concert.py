import cv2 as c,numpy as np,subprocess as sp,sys
sys.path.insert(0,'vendor')
import imageio_ffmpeg as ff
def check(name,width):
 path='TrioLab/Chamber_'+name+'.mp4'
 cap=c.VideoCapture(path)
 assert cap.get(5)==24 and cap.get(3)==width
 a=[]
 for k in range(240):
  ok,f=cap.read();assert ok
  if k in [120,144,169,192,216,239]:
   if width==1280:f=c.resize(f,(1920,1080),interpolation=c.INTER_LANCZOS4)
   a.append(f[245:565,870:1140])
 assert not cap.read()[0]
 return a,sp.check_output([ff.get_ffmpeg_exe(),'-loglevel','error','-i',path,'-vn','-f','s16le','-'])
a,b=check('smooth_edit10',1280)
x,y=check('restored1080',1920)
assert b==y and len(y)>0
print('240 frames 24fps, identical audio')
c.imwrite('TrioLab/CompareHarpHD.png',np.vstack([np.hstack([a[i],x[i],a[i+1],x[i+1]]) for i in (0,2,4)]))
