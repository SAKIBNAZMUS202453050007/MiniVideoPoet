from score_trio import *
from scipy.signal import find_peaks
from functools import lru_cache
import wave
sound=lru_cache(None)(sound)
base=Path('TrioLab')
def run(*args,**kw):
 return subprocess.run([exe,'-v','error','-y',*map(str,args)],check=True,**kw)
silent=base/'Silent.mp4'
run('-i',base/'Trio_audio.mp4','-an','-c:v','copy',silent)
frames,features=inspect(silent)
def compose(features):
 mix=np.zeros((125000,2)); cues=[]
 for j,(name,raw) in enumerate(features.items()):
  x=np.convolve(raw,[.2,.6,.2],'same')
  if max(x)<.35:continue
  loc=find_peaks(np.pad(x,(1,1)),distance=[5,7,5][j],prominence=.1*max(x))[0]-1
  for i in loc:
   if i>55 or x[i]<.16*max(x):continue
   strength=x[i]/max(x)
   note=([0,1,2,1],[0,1,2,1],[0,2,0,1])[j][int(i//15)]
   if j!=1 and strength>.72 and i<45:note=2
   start=int((i+.5)*1600)
   a=sound(j,note)*(.42+.58*strength)
   pan=[-.43,0,.43][j]
   mix[start:start+len(a)]+=a[:,None]*np.sqrt([1-pan,1+pan])
   cues.append([name,start/24000,'CEGA'[note]+str([4,5,3][j]),round(float(strength),3)])
 for delay,g in [(661,.09),(1057,.06),(1923,.045),(3120,.03)]:
  mix[delay:]+=mix[:-delay,::-1]*g
 mix=mix[:96000];mix[-6000:]*=np.linspace(1,0,6000)[:,None]
 return mix*.78/max(.001,np.abs(mix).max()),cues
mix,cues=compose(features)
still,_=compose({k:np.zeros_like(x) for k,x in features.items()})
assert not still.any() and len({c[0] for c in cues})==3
wav=base/'MotionScore.wav'
with wave.open(str(wav),'wb') as w:
 w.setparams((2,2,24000,0,'NONE','NONE'));w.writeframes((mix*32767).astype('<i2').tobytes())
out=base/'MotionScore.mp4'
run('-i',silent,'-i',wav,'-map','0:v','-map','1:a','-c:v','libx264','-crf','14','-t','4','-c:a','aac','-b:a','192k','-movflags','+faststart',out)
a=np.frombuffer(run('-i',out,'-vn','-f','f32le','-',stdout=subprocess.PIPE).stdout,'<f4')
c=cv.VideoCapture(str(out))
print(len(cues),c.get(7),c.get(5),a.std(),abs(a).max(),[sum(r[0]==k for r in cues) for k in features])
assert c.get(7)==60 and .01<a.std()<.4 and abs(a).max()<1
out.with_suffix('.json').write_text(json.dumps(dict(method='Manual instrument regions, optical flow peak timing and dynamics, arranged pitch, Tone.js instrument samples',static_control_peak=float(abs(still).max()),events=cues),indent=2))

