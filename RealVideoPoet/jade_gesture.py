import cv2 as cv,numpy as np,sys,json,subprocess,wave
from pathlib import Path
sys.path.insert(0,'vendor')
import imageio_ffmpeg as ff
from scipy.signal import find_peaks
import matplotlib.pyplot as plt
o=Path('JadeStudy');o.mkdir(exist_ok=True)
src='TrioLab/Jade_Wan14B.mp4'
v=cv.VideoCapture(src);frames=[v.read()[1] for i in range(57)]
# Manual hand regions in half-scale crop with origin (360,160). x,y at wrist, x,y at distal finger region.
key=np.array([[0,141,88,175,116],[3,141,88,180,116],[6,146,90,182,119],[9,149,91,185,120],[12,157,94,201,122],[15,150,98,187,122],[18,146,98,181,122],[21,141,97,176,122],[24,135,96,168,121],[27,132,93,163,120],[30,130,93,161,119],[33,131,93,160,118],[36,132,89,155,115],[39,133,91,159,116],[42,128,61,157,54],[45,109,96,132,96],[48,100,100,125,113],[51,101,100,124,113],[54,100,100,123,113],[56,100,100,124,113]])
coords=np.stack([np.interp(np.arange(57),key[:,0],col) for col in key.T[1:]],1)*2+[360,160,360,160]
gray=[cv.cvtColor(f,6) for f in frames]
signal=[0.]
for i,(x,y,u,w) in enumerate(coords[:-1].round().astype(int)):
 flow=cv.calcOpticalFlowFarneback(gray[i],gray[i+1],None,.5,4,17,4,7,1.5,0)
 arm=np.median(flow[y-11:y+11,x-11:x+11],axis=(0,1))
 tips=flow[w-23:w+4,u-24:u+24]
 signal.append(float(np.median(np.linalg.norm(tips-arm,axis=2))))
s=np.array(signal);s[40:47]=0
p=find_peaks(s,prominence=.55,distance=4)[0]
print(p,s[p])
notes=[(i/16,int([62,66,69,71,74][np.clip(round((coords[i,2]-590)/45),0,4)])) for i in p]
sr=44100
code=Path('TrioLab/jade_score.py').read_text()
# Use existing local string synthesizer with the exact video duration.
code=code[code.index('def play'):code.index("play(notes,'JadeLake.wav')")].replace('10*sr','round(57/16*sr)').replace('a[-sr:]*=np.linspace(1,0,sr)','a[-4000:]*=np.linspace(1,0,4000)')
exec(code)
play(notes,str(o/'gesture.wav'))
exe=ff.get_ffmpeg_exe()
subprocess.run([exe,'-y','-loglevel','error','-i',src,'-i',str(o/'gesture.wav'),'-map','0:v:0','-map','1:a:0','-c:v','copy','-af','volume=0.7','-c:a','aac','-b:a','192k',str(o/'JadeGesture.mp4')],check=True)
fig,ax=plt.subplots(figsize=(8,3))
ax.plot(np.arange(57)/16,signal,color='#245675');ax.axvspan(40/16,47/16,color='gray',alpha=.2,label='Hand lift excluded')
ax.scatter(p/16,s[p],color='#b64529',label='Sound trigger');ax.set(xlabel='Time (s)',ylabel='Relative motion (px/frame)');ax.legend(frameon=False);fig.tight_layout();fig.savefig(o/'motion.png',dpi=210)
(o/'events.json').write_text(json.dumps(dict(anchors=key.tolist(),relative_motion=signal,notes=notes),indent=2))
cap=cv.VideoCapture(str(o/'JadeGesture.mp4'))
assert sum(cap.grab() for _ in range(58))==57
a=np.frombuffer(subprocess.check_output([exe,'-loglevel','error','-i',str(o/'JadeGesture.mp4'),'-map','0:a','-ac','1','-f','f32le','-']),dtype='<f4')
print(len(a)/sr,np.abs(a).max(),notes)
assert np.abs(a).max()<1
import docx,zipfile
from docx.shared import Pt,Cm
d=docx.Document('CourseWork/MiniVideoPoet_Updated_Experiments.docx')
anchor=next(x for x in d.paragraphs if x.text.startswith('B.6.11 '))
def add(txt,size=12):
 z=anchor.insert_paragraph_before(txt);z.paragraph_format.line_spacing=1.5
 for r in z.runs:r.font.name='Times New Roman';r.font.size=Pt(size)
 return z
add('B.6.10.3 Sound from visible hand motion').style='Heading 4'
add('We reused the 57-frame Wan video without changing its pixels. In 20 sampled frames we marked the approximate wrist and finger regions of the hand on the viewer’s right. Linear interpolation supplied the remaining locations. We subtracted median wrist flow from local Farnebäck flow near the fingers to reduce the effect of shared translation. The remaining motion can include rotation, tracking error and changes in finger shape.')
add('After excluding frames 40–46 (zero-based) for a visible hand lift, we selected peaks separated by at least four frames with a prominence of 0.55 pixels per frame. Six peaks triggered synthesized string notes. Horizontal position selected pitch from a fixed five-note scale. The earlier soundtrack used 15 manually placed notes. Neither track supplies ground truth for pluck timing or pitch.')
z=anchor.insert_paragraph_before();z.alignment=1;z.paragraph_format.keep_with_next=True;z.add_run().add_picture(str(o/'motion.png'),width=Cm(15))
add('Figure K2. Finger-region motion relative to the wrist. Shading marks the manually excluded interval. Dots indicate sound triggers, not verified string contacts.',11)
dest='CourseWork/MiniVideoPoet_Gesture_Study.docx';d.save(dest);print(len(docx.Document(dest).inline_shapes),zipfile.ZipFile(dest).testzip())
