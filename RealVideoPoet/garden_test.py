from pathlib import Path
import cv2 as cv,numpy as np,sys
sys.path.insert(0,'vendor')
import imageio_ffmpeg as ff
d=Path('GardenTest');d.mkdir(exist_ok=True)
v=cv.VideoCapture('HanfuVerified/Garden10.mp4')
ws=[]
for name in ['Animation','Continuation']:
 w=ff.write_frames(str(d/(name+'.mp4')),(1280,720),fps=12,quality=9,macro_block_size=1,pix_fmt_in='bgr24');w.send(None);ws.append(w)
for i in range(120):
 a=v.read()[1]
 y=cv.cvtColor(a,cv.COLOR_BGR2YCrCb)
 l=y[:,:,0].astype('float32')
 diff=l-cv.GaussianBlur(l,(0,0),1.15)
 y[:,:,0]=np.clip(np.rint(l+.34*np.clip(diff,-12,12)),0,255)
 b=cv.cvtColor(y,cv.COLOR_YCrCb2BGR)
 for w in ws[int(i>=60):]:w.send(b.tobytes())
for w in ws:w.close()
v.release()
for name,n in [('Animation',60),('Continuation',120)]:
 v=cv.VideoCapture(str(d/(name+'.mp4')))
 assert sum(v.read()[0] for _ in range(n+1))==n
 v.release()
exec(Path('repair_flow.py').read_text().split("run(d/'Garden10")[0].replace("Path('HanfuVerified')","Path('GardenTest')"))
run(d/'Continuation.mp4','Garden',710,290)
