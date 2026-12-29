from sunset import *
from scipy.io import wavfile
from scipy.signal import find_peaks
from pathlib import Path
import json
p=Path('TrioLab')
def motion(a):
 e=np.sqrt((a.reshape(-1,1000)**2).mean(1))
 return np.cumsum(.88*e/(.075+e))/12
def write(name,a,prefix=None):
 phase=motion(a)
 wavfile.write(p/(name+'.wav'),24000,(a.clip(-1,1)*32767).astype('<i2'))
 with subprocess.Popen([exe,'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','24','-i','-','-i',str(p/(name+'.wav')),'-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-c:a','aac',str(p/(name+'.mp4'))],stdin=subprocess.PIPE) as proc:
  if prefix:
   for f in prefix:proc.stdin.write(f.tobytes())
   def mast(f):return np.where(f[150:290,1100:1500].max(2)<120)[1].mean()+1100
   x=mast(prefix[-1])
   candidates=np.linspace(0,4,4001)
   offset=candidates[np.argmin(abs(1390-44*candidates-16+515*.023*np.sin(1.9*candidates)-x))]
   phase[48:]+=offset-phase[47]
   print(x,offset,phase[47])
  for t in phase[48 if prefix else 0:]:proc.stdin.write(frame(float(t)).tobytes())
  proc.stdin.close();assert proc.wait()==0
 return phase
# Prefix-only audio continuation with signal autocorrelation and a boundary crossfade.
def predict(prefix):
 x=prefix.reshape(-1,240)
 env=np.linalg.norm(x,axis=1)
 score=[np.dot(env[-70:],env[-70-i:-i])/(1e-9+np.linalg.norm(env[-70-i:-i])) for i in range(40,125)]
 period=(np.argmax(score)+40)*240
 y=prefix.copy()
 while len(y)<144000:
  z=y[-period:].copy()
  z[:180]*=np.linspace(0,1,180)
  z[:180]+=np.linspace(y[-1],0,180)
  y=np.r_[y,z]
 y=y[:144000];y[-7200:]*=np.linspace(1,0,7200)
 return y
if not (p/'SailMusic.mp4').exists():
 sr,a=wavfile.read('Duet/input3.wav');assert sr==24000
 write('SailMusic',a[:144000].astype(float)/32768)
subprocess.run([exe,'-loglevel','error','-y','-i',str(p/'SailMusic.mp4'),'-t','2','-c:v','libx264','-crf','12','-c:a','aac',str(p/'Prefix.mp4')],check=True)
def forecast(source):
 cap=cv.VideoCapture(str(source))
 assert cap.get(7)==48
 frames=[cap.read()[1][:,:,::-1] for _ in range(48)]
 prefix=np.frombuffer(subprocess.check_output([exe,'-v','error','-i',str(source),'-vn','-ar','24000','-ac','1','-f','f32le','-']),'<f4')[:48000]
 return write('SailForecast',predict(prefix.copy()),frames)
v=forecast(p/'Prefix.mp4')
sr,a=wavfile.read('Duet/input3.wav')
u=motion(a[:144000].astype(float)/32768)
assert not np.allclose(u[48:],v[48:]) and not motion(a*0.).any()
json.dump(dict(prefix_seconds=2,method='Fixed procedural sailing scene. Audio RMS drives simulation time. Autocorrelation of the audio prefix selects a repeating continuation. Mast location recovered from final prefix frame. No future video input.',mean_phase_difference=float(abs(u[48:]-v[48:]).mean())),open(p/'SailTest.json','w'))
