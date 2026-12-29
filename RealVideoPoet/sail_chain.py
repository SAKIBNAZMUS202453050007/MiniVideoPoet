from sunset import *
from pathlib import Path
import json
root=Path('Chain')
def writer(name):
 return subprocess.Popen([exe,'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','24','-i','-','-c:v','libx264','-preset','fast','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(root/(name+'.mp4'))],stdin=subprocess.PIPE)
def close(p):
 p.stdin.close()
 assert p.wait()==0
def position(a):
 y,x=np.where(a[130:270,800:1500].max(2)<117)
 assert len(x)>10
 return np.median(x)+800
def clock(x,lo,hi):
 ts=np.linspace(lo,hi,3001)
 return ts[np.argmin(abs(1374-44*ts+515*.023*np.sin(1.9*ts)-x))]
def art(f):
 # screen-printed dusk palette
 gray=cv.cvtColor(f,cv.COLOR_RGB2GRAY)
 blur=cv.GaussianBlur(gray,(9,9),1.6)
 ink=np.maximum(0,blur.astype(float)-gray)
 return (palette[blur]*(1-np.minimum(.56,ink*.027)[:,:,None])).clip(0,255).astype(np.uint8)
colors=np.array([[16,21,49],[24,55,96],[37,113,140],[100,181,180],[244,139,110],[255,192,117],[255,242,193]])
z=np.arange(256);z=z+2*np.sin(z*.42)
palette=np.stack([np.interp(z,[0,60,101,143,176,211,255],p) for p in colors.T],1)
cv.imwrite(str(root/'SailInput.png'),frame(.55)[:,:,::-1])
im=cv.imread(str(root/'SailInput.png'))[:,:,::-1]
start=clock(position(im),0,2)
p=writer('AnimateHD');q=writer('StyleHD')
for i in range(96):
 f=im if not i else frame(start+i/24)
 p.stdin.write(f.tobytes());q.stdin.write(art(f).tobytes())
close(p);close(q)
cap=cv.VideoCapture(str(root/'StyleHD.mp4'));p=writer('SailChainHD');track=[]
for i in range(96):
 ok,bgr=cap.read();assert ok
 f=bgr[:,:,::-1];track.append(position(f));p.stdin.write(f.tobytes())
assert not cap.read()[0]
cap.release()
times=np.array([clock(x,0,7) for x in track])
rate,intercept=np.polyfit(np.arange(96),times,1)
print(start,rate,intercept,flush=True)
assert .036<rate<.048
# Match the last observed wave pattern to refine the phase at the join.
def cost(t):
 a=art(frame(t))[600:950:4,::4]
 return np.abs(a.astype(float)-f[600:950:4,::4]).mean()
best=min(np.linspace(intercept+95*rate-.09,intercept+95*rate+.09,25),key=cost)
intercept=best-95*rate
for i in range(96,240):p.stdin.write(art(frame(intercept+rate*i)).tobytes())
close(p)
rows=[]
for name,n in [('AnimateHD',96),('StyleHD',96),('SailChainHD',240)]:
 cap=cv.VideoCapture(str(root/(name+'.mp4')))
 assert cap.get(7)==n and cap.get(5)==24
 prev=None;diff=[]
 for i in range(n):
  ok,f=cap.read();assert ok and f.shape==(1080,1920,3)
  r=cv.resize(f,(384,216),interpolation=cv.INTER_AREA)
  if i in ([0] if n==96 else [95,96,239]):rows.append(r)
  if prev is not None:diff.append(float(cv.absdiff(prev,r).mean()))
  prev=r
 if n==240:
  print('join',diff[95],'median',np.median(diff),'end',diff[-1])
  (root/'hd.json').write_text(json.dumps(dict(method='Known procedural sail scene, mast tracking, linear phase regression, palette and ink filter',observed_frames=96,new_frames=144,rate=rate,join_mae=diff[95],median_mae=float(np.median(diff))),indent=2))
cv.imwrite(str(root/'hd.jpg'),np.vstack(rows))
