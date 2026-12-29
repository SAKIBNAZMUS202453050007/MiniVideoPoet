from pathlib import Path
import subprocess as sp, sys,json,cv2,numpy as np
sys.path.insert(0,'vendor')
import imageio_ffmpeg
ff=imageio_ffmpeg.get_ffmpeg_exe()
root=Path('TrioLab')
def sound(p):
 return np.frombuffer(sp.check_output([ff,'-v','error','-i',str(p),'-vn','-ac','1','-ar','24000','-f','f32le','-']),'<f4')
def timing(a,m):
 a=np.pad(a[:96000],(0,max(0,96000-len(a))))
 spec=np.abs(np.fft.rfft(a.reshape(60,1600)*np.hanning(1600)))
 hits=np.maximum(0,np.diff(spec,axis=0,prepend=0)).sum(1)
 def norm(x):return (x-x.mean())/(x.std()+1e-7)
 h=norm(np.convolve(hits,[.25,.5,.25],'same'))
 motion=norm(m)
 # bounded dynamic programming over monotonic frame timestamps at 120 Hz
 cost={0:0}; paths={0:[]}
 for i in range(60):
  nc={};npth={}
  for t in cost:
   for d in range(6,11):
    end=t+d
    if abs(end-8*(i+1))>9:continue
    target=np.interp((t+end)/16-.5,np.arange(60),h)
    score=cost[t]+(motion[i]-target)**2+.14*(8-d)**2
    if score<nc.get(end,np.inf):nc[end]=score;npth[end]=paths[t]+[d]
  cost,paths=nc,npth
 return paths[480]
for name in ['Trio','Trio2','Trio3']:
 p=root/(name+'_audio.mp4')
 a=sound(p)
 assert np.std(a)>.001
 cap=cv2.VideoCapture(str(p)); frames=[cap.read()[1] for _ in range(61)]
 assert all(f.shape==(720,1280,3) for f in frames)
 m=np.abs(np.diff(np.array([cv2.resize(cv2.cvtColor(f,6),(320,180)) for f in frames],dtype=float),axis=0)).mean((1,2))
 d=timing(a,m);control=timing(np.roll(a,12000),m)
 times=np.cumsum([0]+d[:-1])
 expr='0'+''.join('+%d*eq(N,%d)'%(v,i) for i,v in enumerate(times) if i)
 out=root/(name+'_rhythm.mp4')
 sp.run([ff,'-loglevel','error','-y','-i',str(p),'-vf',"trim=end_frame=60,settb=1/120,setpts='"+expr+"',fps=30,tpad=stop_mode=clone:stop_duration=0.2",'-af','apad','-t','4','-c:v','libx264','-crf','15','-c:a','aac','-b:a','192k','-movflags','+faststart',str(out)],check=True)
 c=cv2.VideoCapture(str(out));assert c.get(7)==120 and c.get(5)==30 and np.std(sound(out))>.001
 stats=dict(input=name,ticks120=d,changed_times=int(sum(times!=np.cumsum([0]+control[:-1]))),mean_pixel_change=m.mean())
 print(name,stats['changed_times'],stats['mean_pixel_change'])
 out.with_suffix('.json').write_text(json.dumps(stats))
