import cv2 as c,numpy as np,sys,subprocess as sp
sys.path.insert(0,'vendor')
import imageio_ffmpeg as ff
root='TrioLab/'
src=root+'Chamber_smooth_edit10.mp4'
dst=root+'Chamber_harp10.mp4'
v=c.VideoCapture(root+'Trio2_audio.mp4')
a=[v.read()[1][220:415,510:800].copy() for _ in range(61)]
v.release()
flow=c.DISOpticalFlow_create(c.DISOPTICAL_FLOW_PRESET_MEDIUM)
grid=np.indices(a[0].shape[:2],np.float32)[::-1].transpose(1,2,0).copy()
mask=np.zeros(a[0].shape[:2],np.float32)
c.fillPoly(mask,[np.int32([(48,42),(168,42),(213,79),(229,160),(55,160)])],1)
mask=c.GaussianBlur(mask,(31,31),5)[:,:,None]
def gray(f):return c.cvtColor(f,c.COLOR_BGR2GRAY)
def shift(f,t):
 # match harp neck and sleeve to follow camera drift
 def offset(x,y,w,h):
  r=c.matchTemplate(gray(t)[y-18:y+h+18,x-18:x+w+18],gray(f)[y:y+h,x:x+w],c.TM_CCOEFF_NORMED)
  return np.array(c.minMaxLoc(r)[3],np.float32)-18
 d=offset(74,20,74,38)
 e=offset(191,111,55,47)
 return c.remap(f,grid-d-np.clip((grid[:,:,0:1]-143)/66,0,1)*(e-d),None,c.INTER_CUBIC,borderMode=c.BORDER_REFLECT)
keys=[0,1,4,6,7,8,10,12,14,15,16,21,24,26,28,29,30,31,44,48,52,56,57,58,59,60]
def patch(i):
 j=np.searchsorted(keys,i,side='right')
 l,r=keys[j-1:j+1];u=(i-l)/(r-l)
 x=shift(a[l],a[round(i)])
 if u==0:return x
 y=shift(a[r],a[round(i)])
 def warp(b,h,t):
  m=flow.calc(gray(b),gray(h),None)
  return c.remap(b,grid-m*t,None,c.INTER_CUBIC,borderMode=c.BORDER_REFLECT)
 b,h=warp(x,y,u),warp(y,x,1-u)
 w=u**3/(u**3+(1-u)**3)
 mix=c.addWeighted(b,1-w,h,w,0)
 bad=c.GaussianBlur(gray(c.absdiff(b,h)),(9,9),0)>12
 mix[bad]=(b if u<.5 else h)[bad]
 return mix
v=c.VideoCapture(src)
p=sp.Popen([ff.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1280x720','-r','24','-i','-','-i',src,'-map','0:v','-map','1:a','-c:a','copy','-c:v','libx264','-crf','14','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',dst],stdin=sp.PIPE)
for k in range(240):
 ok,f=v.read();assert ok
 if k>=120:
  t=f[220:415,510:800]
  b=patch((k-120)/2)
  b=c.addWeighted(b,1.38,c.GaussianBlur(b,(5,5),1.1),-.38,0)
  t[:]=np.rint(t*(1-mask)+b*mask)
 p.stdin.write(f.tobytes())
p.stdin.close();assert p.wait()==0
def audio(path):return sp.check_output([ff.get_ffmpeg_exe(),'-v','error','-i',path,'-vn','-f','s16le','-'])
assert audio(src)==audio(dst)
v=c.VideoCapture(dst);assert v.get(5)==24
shots=[]
for k in range(240):
 ok,f=v.read();assert ok
 if k>=120 and k%5==0:shots.append(f[255:386,560:740])
assert not v.read()[0]
c.imwrite(root+'harpReview.png',np.vstack([np.hstack(shots[i:i+6]) for i in range(0,24,6)]))
print('240 frames, audio identical')

