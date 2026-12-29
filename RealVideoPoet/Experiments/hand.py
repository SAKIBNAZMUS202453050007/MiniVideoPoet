from pathlib import Path
exec(Path('Experiments/keys.py').read_text(encoding='utf-8-sig').split('with wave.open')[0])
notes=json.loads((o/'notes.json').read_text())['generated']
v=cv.VideoCapture(str(o/'Sequence.mp4'))
w=ff.write_frames(str(o/'HandsSilent.mp4'),(1280,720),fps=24,quality=9,macro_block_size=1,pix_fmt_in='bgr24');w.send(None)
def link(im,a,b,r,light):
 a=np.array(a);b=np.array(b)
 axis=b-a;normal=np.array([-axis[1],axis[0]])/(np.linalg.norm(axis)+1e-6)
 def pt(a):return tuple(np.round(a).astype(int))
 for k in range(r,-1,-1):
  angle=np.arccos(k/r)
  for sign in [-1,1]:
   val=.35+.5*np.sin(angle)+.26*np.exp(-((k/r*sign+.37)/.19)**2)
   color=tuple(np.minimum(np.array(light)*val,255))
   cv.line(im,pt(a+normal*k*sign),pt(b+normal*k*sign),color,2,cv.LINE_AA)
 for p in [a,b]:
  for rr,c in [(r+1,(18,23,31)),(r-2,(68,115,168)),(r-5,(41,47,57)),(4,(136,202,237))]:
   cv.circle(im,pt(p),rr,c,-1,cv.LINE_AA)
for j in range(192):
 ok,f=v.read();assert ok
 i=j//12;k=notes[i];u=j%12
 def center(n):return np.clip(notes[np.clip(n,0,15)],2,5)
 c=center(i);nxt=center(i+1)
 z=np.clip((u-7)/5,0,1);z=z*z*(3-2*z)
 mid=137+143*((1-z)*c+z*nxt)
 arm=f.copy()
 gold=(105,178,229);steel=(86,85,83)
 link(arm,(mid,750),(mid,640),42,steel)
 link(arm,(mid-119,639),(mid+119,639),27,steel)
 for h in range(-2,3):
  press=min(1,(u+1)/2,max(0,(9-u)/3)) if h==k-c else 0
  start=(mid+59*h,628)
  # A two-link actuator extends to the key, with fixed link lengths in depth.
  reach=146-9*abs(h)+press*24;dx=84*h
  D=np.hypot(dx,reach);radius=126
  height=np.sqrt(radius**2-(D/2)**2)
  joint=(start[0]+dx*.5,start[1]-reach*.5-.39*height)
  end=(mid+143*h,628-reach)
  link(arm,start,joint,15,steel)
  link(arm,joint,end,12,gold)
  cv.circle(arm,tuple(np.int32(end)),7,(150,247,255) if press else (29,41,55),-1,cv.LINE_AA)
 changed=np.any(arm!=f,axis=2)
 shadow=cv.GaussianBlur(np.roll(changed.astype('float32'),(12,8),(0,1)),(31,31),7)
 shadow[:12]=0;shadow[changed]=0
 arm=(arm*(1-.38*shadow[:,:,None])).astype('uint8')
 w.send(arm.tobytes())
 if j in [4,40]:cv.imwrite(str(o/('arm%d.jpg'%j)),cv.resize(arm,(640,360)))
w.close()
subprocess.run([ff.get_ffmpeg_exe(),'-loglevel','error','-y','-i',str(o/'HandsSilent.mp4'),'-i',str(o/'03_Continuation.mp4'),'-map','0:v','-map','1:a','-c','copy',str(o/'05_Mechanical.mp4')],check=True)
