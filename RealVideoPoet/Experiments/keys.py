import torch as t,torch.nn as nn,numpy as np,cv2 as cv,zipfile,io,sys,wave,subprocess,json,glob
from pathlib import Path
import xml.etree.ElementTree as ET
sys.path.insert(0,'vendor')
import imageio_ffmpeg as ff
o=Path('Experiments')
t.set_num_threads(3);t.manual_seed(16)
sr=24000
freq=440*2**((np.array([60,62,64,65,67,69,71,72])-69)/12)
def hear(a):
 spec=abs(np.fft.rfft(a.reshape(-1,12000)*np.hanning(12000),axis=1))
 return np.argmin(abs(freq[None,:]-2*spec.argmax(1)[:,None]),1)
def piano(notes):
 # Coupled slightly detuned strings with stretched partials and hammer noise
 r=np.random.default_rng(8);m=np.zeros(len(notes)*12000+36000)
 for i,k in enumerate(notes):
  x=np.arange(36000)/sr;f=freq[k];s=r.normal(0,.028,len(x))*np.exp(-170*x)
  for h in range(1,18):
   w=2*np.pi*h*f*np.sqrt(1+.00018*h*h)
   s+=(np.sin(w*x)+.52*np.sin(w*x*1.0013))*np.exp(-(2+.57*h)*x)*np.sin(.32*h)/(h**1.38)
  m[i*12000:i*12000+len(x)]+=s*(1-np.exp(-500*x))*np.exp(-np.maximum(x-.47,0)*18)
 for delay in [1361,2147,3823]:m[delay:]+=.09*m[:-delay]
 m=m[:-36000];m[-1000:]*=np.linspace(1,0,1000)
 return .85*m/abs(m).max()
def render(notes,name):
 path=str(o/(name+'.mp4'));w=ff.write_frames(path,(1280,720),fps=24,quality=9,macro_block_size=1,pix_fmt_in='bgr24');w.send(None)
 y,x=np.indices((720,1280),dtype=np.float32)
 lum=1-.33*((x-570)/800)**2-.23*((y-300)/520)**2
 base=np.uint8(lum[:,:,None]*np.array([31,36,43]))
 def box(a,x,y,u,v,c,r=0):
  cv.rectangle(a,(x,y),(u,v),c,-1)
 for h in [66,69,157,643,649]:cv.line(base,(0,h),(1279,h),(80,151,195),2)
 cv.putText(base,'N O C T U R N E',(498,44),cv.FONT_HERSHEY_COMPLEX,.75,(139,201,228),1,cv.LINE_AA)
 for k in range(8):
  l=68+143*k
  box(base,l,98,l+139,615,(10,13,16))
  for h in range(184,581):
   b=int(233-77*np.exp(-(h-184)/55)+12*np.sin((h-200)/134))
   cv.line(base,(l,h),(l+138,h),(b-21,b-5,b),1)
  box(base,l,581,l+138,610,(156,176,182))
  box(base,l,580,l+138,582,(233,242,249))
  cv.circle(base,(l+69,127),16,(51,69,83),-1,cv.LINE_AA)
 for k in [0,1,3,4,5]:
  l=68+143*k+95
  for a,b,c in [(110,434,(63,67,71)),(100,429,(11,14,18)),(92,410,(42,43,48)),(88,406,(23,25,27))]:box(base,l,182,l+a,b,c)
  cv.line(base,(l+6,402),(l+85,402),(91,93,97),2)
 for i,k in enumerate(notes):
  l=68+143*int(k)
  for j in range(12):
   f=base.copy();p=min(1,(j+1)/2,(12-j)/3);dep=round(17*p)
   f[461+dep:611+dep,l:l+139]=base[461:611,l:l+139]
   f[435:582+dep,l:l+139]=cv.addWeighted(f[435:582+dep,l:l+139],1-.7*p,np.full_like(f[435:582+dep,l:l+139],(105,187,233)),.7*p,0)
   cv.circle(f,(l+69,127),14,(99,198,255),-1,cv.LINE_AA)
   for u in range(len(notes)):cv.circle(f,(640+(u-len(notes)//2)*28,682),5 if u!=i else 8,(85,174,238) if u<=i else (58,65,70),-1,cv.LINE_AA)
   w.send(f.tobytes())
 w.close();return path
def see(path):
 v=cv.VideoCapture(path);a=[]
 while True:
  ok,f=v.read()
  if not ok:break
  if int(v.get(1))%12==6:
   patches=f[470:550,68:1212].reshape(80,8,143,3).astype(float).mean((0,2))
   a.append(int(np.argmax(patches[:,2]-patches[:,0])))
 v.release();return a
def mux(path,a,name):
 dest=str(o/(name+'.mp4'))
 subprocess.run([ff.get_ffmpeg_exe(),'-loglevel','error','-y','-i',path,'-f','f32le','-ar','24000','-ac','1','-i','-','-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac','-b:a','192k',dest],input=a.astype('<f4').tobytes(),check=True)
 raw=subprocess.check_output([ff.get_ffmpeg_exe(),'-loglevel','error','-i',dest,'-map','0:a','-ar','24000','-f','f32le','-'])
 heard=hear(np.frombuffer(raw,dtype='<f4')[:len(a)]);seen=see(dest)
 print(name,seen,heard.tolist(),flush=True);assert np.array_equal(heard,seen)
def learn(prefix):
 z=zipfile.ZipFile(glob.glob('Experiments/music21*.whl')[0]);seq=[]
 for file in z.namelist():
  if '/bach/' not in file or not file.endswith('.mxl'):continue
  q=zipfile.ZipFile(io.BytesIO(z.read(file)))
  root=ET.fromstring(q.read(next(x for x in q.namelist() if x.lower().endswith(('.xml','.musicxml')) and 'META-INF' not in x)))
  part=root.find('part')
  if part is None:continue
  a=[7*int(n.findtext('octave'))+'CDEFGAB'.index(n.findtext('step')) for n in part.findall('.//note/pitch')]
  if len(a)<17:continue
  for i in range(0,len(a)-16,3):
   b=np.array(a[i:i+17]);b-=b.min()
   for j in range(8-max(b)):seq.append(b+j)
 X=t.tensor(np.array(seq)).long();print('windows',len(X),flush=True)
 net=nn.GRU(8,48,batch_first=True);head=nn.Linear(48,8)
 opt=t.optim.AdamW([*net.parameters(),*head.parameters()],lr=.006)
 def run(x):return head(net(nn.functional.one_hot(x,8).float())[0])
 for i in range(600):
  b=X[t.randint(len(X),(48,))]
  loss=nn.functional.cross_entropy(run(b[:,:-1]).flatten(0,1),b[:,1:].flatten())
  opt.zero_grad();loss.backward();opt.step()
 t.save([net.state_dict(),head.state_dict()],o/'bach.pt')
 b=t.tensor([list(prefix)],dtype=t.long)
 for i in range(12):b=t.cat((b,t.multinomial((run(b)[:,-1]/.95).softmax(-1),1)),1)
 return b[0].tolist()
with wave.open('Piano/input.wav') as w:a=np.frombuffer(w.readframes(w.getnframes()),'<i2')/32768.
path=render(hear(a),'SilentKeys')
mux(path,a,'01_AudioToKeys')
notes=see(path);mux(path,piano(notes),'02_KeysToAudio')
prefix=hear(a[:48000]);assert np.array_equal(prefix,notes[:4])
new=learn(prefix)
mux(render(new,'Sequence'),np.r_[a[:48000],piano(new[4:])],'03_Continuation')
(o/'notes.json').write_text(json.dumps(dict(original=notes,generated=new)))

