"""Scene-specific motion synthesis. Render from a fitted temporal RBF basis."""
from score_trio import *
from scipy.io import wavfile
import torch
from functools import lru_cache
sound=lru_cache(None)(sound)
folder=Path('TrioLab')
rate,a=wavfile.read('Duet/input3.wav')
if a.dtype.kind=='i':a=a.astype(float)/32768
assert rate==24000 and a.ndim==1
a=a[:96000].astype('float32')
def clock(w):
 spec=np.abs(np.fft.rfft(w.reshape(-1,800)*np.hanning(800)))
 attacks=np.maximum(0,np.diff(spec,axis=0,prepend=0)).sum(1)
 rms=np.sqrt((w.reshape(-1,800)**2).mean(1))
 speed=np.convolve(.56*rms/(.09+rms)+.33*attacks/(12+attacks),[.2,.6,.2],'same')
 return np.minimum(60,np.r_[0,np.cumsum(.92*speed[:-1])])
def extend(prefix):
 # Infer chords only from the given two seconds, using recorded templates.
 import itertools
 options=list(itertools.product(range(4),repeat=3))
 def chord(row):
  y=np.zeros(30000)
  for j,k in enumerate(row):
   t=6000 if j==2 else 0
   y[t:t+22000]+=sound(j,k)
  return y
 templates=np.stack([chord(r)[:12000] for r in options])
 prev=np.zeros(30000);seq=[]
 for part in prefix.reshape(-1,12000):
  i=((templates+prev[:12000]-part)**2).mean(1).argmin()
  seq.append(options[i]); prev+=chord(seq[-1]);prev=np.pad(prev[12000:],(0,12000))
 suffix=np.zeros(78000);suffix[:30000]+=prev
 for i,row in enumerate([seq[1],seq[0],seq[2],(0,0,0)]):
  suffix[12000*i:12000*i+30000]+=chord(row)
 suffix[42000:48000]*=np.linspace(1,0,6000)
 return np.r_[prefix,suffix[:48000]]
device='cuda' if torch.cuda.is_available() else 'cpu'
t=torch.arange(61,device=device,dtype=torch.float32)
def kernel(q):
 return torch.exp(-.5*((q[:,None]-t)/.79)**2)
v=cv.VideoCapture(str(folder/'Silent.mp4'))
data=np.stack([v.read()[1] for _ in range(61)])
v.release()
W=torch.linalg.solve(kernel(t)+torch.eye(61,device=device)*.0001,torch.tensor(data.reshape(61,-1),device=device,dtype=torch.float32))
del data
def render(name,w):
 phase=clock(w)
 print(name,len(w),phase[-1],flush=True)
 wavfile.write(folder/(name+'.wav'),rate,(w.clip(-1,1)*32767).astype('<i2'))
 q=kernel(torch.tensor(phase,device=device,dtype=torch.float32))
 q/=q.sum(1,keepdim=True)
 dest=folder/(name+'.mp4')
 with subprocess.Popen([exe,'-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1280x720','-r','30','-i','-','-i',str(dest.with_suffix('.wav')),'-c:v','libx264','-crf','15','-pix_fmt','yuv420p','-c:a','aac','-movflags','+faststart',str(dest)],stdin=subprocess.PIPE) as proc:
  for chunk in q.split(4):
   proc.stdin.write((chunk@W).clamp(0,255).byte().cpu().numpy().tobytes())
  proc.stdin.close();assert proc.wait()==0
 return phase
x=render('MusicDriven',a)
b=extend(a[:48000])
y=render('Continuation',b)
assert np.allclose(x[:60],y[:60]) and not np.allclose(x[60:],y[60:]) and clock(a*0).max()==0
json.dump(dict(method='Audio energy and attacks control temporal RBF interpolation of 61 Wan frames. Fixed scene. Continuation varies four chords from a two-second prefix using sample matching and rules. Visual basis contains full clip.',original=x.tolist(),continued=y.tolist()),open(folder/'phases.json','w'))

