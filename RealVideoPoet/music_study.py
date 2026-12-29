from pathlib import Path
import numpy as np,cv2 as cv,sys,subprocess,json,wave,torch
sys.path.insert(0,'vendor')
import imageio_ffmpeg as ff
exe=ff.get_ffmpeg_exe()
o=Path('MusicStudy');o.mkdir(exist_ok=True)
freq=440*2**((np.array([60,62,64,65,67,69,71,72])-69)/12)
sr=24000
events=[(15,[0,2,4]),(6,[1]),(9,[2,4]),(3,[]),(12,[3,5]),(6,[4]),(18,[2,4,7]),(3,[]),(9,[5]),(6,[4,6]),(12,[1,3,5]),(9,[2]),(6,[1]),(18,[0,2,4]),(6,[])]
def roll(events):
 return np.concatenate([np.tile(np.isin(np.arange(8),keys),(n,1)) for n,keys in events])
def synth(r,rich=False):
 y=np.zeros(len(r)*1000)
 for k in range(8):
  edges=np.flatnonzero(np.diff(np.r_[0,r[:,k],0]))
  for l,h in edges.reshape(-1,2):
   x=np.arange((h-l)*1000)/sr
   phase=2*np.pi*freq[k]*x
   tone=np.sin(phase)+.15*np.sin(phase*2)
   if rich:
    tone+=.5*np.sin(phase*1.0007)+sum(.5/j*np.sin(j*phase*(1+.00012*j*j))*np.exp(-j*x) for j in range(2,13))
   y[l*1000:h*1000]+=tone*np.exp(-1.5*x)*np.minimum(x*300,1)*np.minimum((len(x)/sr-x)*80,1)
 return .87*y/max(abs(y))
def hear(y):
 frames=y.reshape(-1,1000)
 phase=2*np.pi*np.arange(1000)[:,None]*freq/sr
 bank=np.column_stack([np.sin(phase),np.cos(phase)])
 weights=np.hanning(1000)
 coeff=(frames*weights)@np.linalg.pinv(bank*weights[:,None]).T
 mag=np.hypot(coeff[:,:8],coeff[:,8:])
 mag[:,7]=np.maximum(0,mag[:,7]-.19*mag[:,0])
 return (mag>.04)&(mag>mag.max(1,keepdims=True)*.23)
def draw(r,name):
 path=str(o/(name+'.mp4'))
 w=ff.write_frames(path,(960,540),fps=24,quality=9,pix_fmt_in='bgr24',macro_block_size=1);w.send(None)
 for i,keys in enumerate(r):
  f=np.full((540,960,3),(33,24,19),np.uint8)
  def txt(s,x,y,size=.65):cv.putText(f,s,(x,y),0,size,(226,221,201),1,cv.LINE_AA)
  txt('K E Y B O A R D    /    '+name.upper(),44,43)
  txt('%.2f s'%(i/24),826,43)
  for k,key in enumerate(keys):
   x=48+k*108
   for j in np.flatnonzero(r[i:i+32,k]):cv.rectangle(f,(x+9,241-5*j),(x+93,245-5*j),(184,184,67),-1)
   cv.rectangle(f,(x,256),(x+102,466+int(key)*8),(94,186,241) if key else (226,234,239),-1)
   cv.putText(f,'CDEFGABC'[k]+str(4+(k==7)),(x+34,444),0,.72,(45,38,30),2,cv.LINE_AA)
  for k in [0,1,3,4,5]:
   x=48+k*108;cv.rectangle(f,(x+77,256),(x+132,375),(26,19,15),-1)
  cv.line(f,(48,505),(48+int(864*(i+1)/len(r)),505),(94,186,241),4)
  w.send(f.tobytes())
 w.close();return path
def see(path):
 cap=cv.VideoCapture(path);a=[]
 while True:
  ok,f=cap.read()
  if not ok:break
  a.append([float(f[390:410,80+108*k:110+108*k,0].mean())<160 for k in range(8)])
 cap.release();return np.array(a)
def mux(path,y,name):
 dest=str(o/(name+'.mp4'))
 subprocess.run([exe,'-loglevel','error','-y','-i',path,'-f','f32le','-ar','24000','-ac','1','-i','-','-map','0:v','-map','1:a','-c:v','copy','-c:a','aac','-b:a','192k',dest],input=y.astype('<f4').tobytes(),check=True)
 raw=subprocess.check_output([exe,'-loglevel','error','-i',dest,'-map','0:a','-ar','24000','-f','f32le','-'])
 a=hear(np.frombuffer(raw,dtype='<f4')[:len(y)]);v=see(dest)
 return dict(frames=len(v),matched=int((a==v).all(1).sum()),seconds=len(v)/24)
r=roll(events);audio=synth(r)
with wave.open(str(o/'chords.wav'),'wb') as w:
 w.setparams((1,2,sr,0,'NONE','NONE'));w.writeframes((audio*32767).astype('<i2').tobytes())
heard=hear(audio)
path=draw(heard,'key motion')
seen=see(path)
results={'input_matches':int((heard==r).all(1).sum()),'audio_to_video':mux(path,audio,'AudioToVideo'),'video_to_audio':mux(path,synth(seen,True),'VideoToAudio')}
net=torch.nn.GRU(8,48,batch_first=True);head=torch.nn.Linear(48,8)
a,b=torch.load('Experiments/bach.pt',map_location='cpu',weights_only=True)
net.load_state_dict(a);head.load_state_dict(b)
torch.manual_seed(31)
prefix=heard[:69]
lead=[int(np.flatnonzero(row)[-1]) for j,row in enumerate(prefix) if row.any() and (not j or not np.array_equal(row,prefix[j-1]))]
n=len(lead)
with torch.no_grad():
 for _ in range(12):
  z=net(torch.nn.functional.one_hot(torch.tensor([lead]),8).float())[0]
  logits=head(z)[0,-1];logits[lead[-1]]=-torch.inf
  lead.append(int(torch.multinomial(logits.softmax(0),1)))
tail=roll([(length,[k]) for length,k in zip([9,6,12,9,6,15]*2,lead[n:])])
results['lead']=lead
results['continuation']=mux(draw(np.vstack([prefix,tail]),'continuation'),np.r_[audio[:69000],synth(tail,True)],'AVContinuation')
print(results);(o/'scores.json').write_text(json.dumps(results,indent=2))
rng=np.random.default_rng(76)
checks=[]
for j in range(10):
 test=roll([(int(rng.integers(4,19)),rng.choice(8,int(rng.integers(0,4)),replace=False)) for i in range(14)])
 if not test.any():continue
 checks.append([len(test),*[int((hear(synth(test,k))==test).all(1).sum()) for k in [False,True]]])
results['extra_tests_frames_simple_rich']=checks
print(np.sum(checks,0))
(o/'scores.json').write_text(json.dumps(results,indent=2))
v=cv.VideoCapture(str(o/'AudioToVideo.mp4'));cv.imwrite(str(o/'preview.jpg'),v.read()[1]);v.release()
