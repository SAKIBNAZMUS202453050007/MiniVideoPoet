from pathlib import Path
exec(Path('music_study.py').read_text(encoding='utf-8-sig').split('r=roll(events);audio')[0])
import csv
o=Path('AudioAudit');o.mkdir(exist_ok=True)
rng=np.random.default_rng(20261229)
results=[];arrays=[]
for i in range(10):
 r=roll([(int(rng.integers(4,19)),rng.choice(8,int(rng.integers(0,4)),replace=False)) for _ in range(14)])
 name=f'Test{i+1:02d}'
 path=draw(r,name+' silent')
 visible=see(path)
 y=synth(visible,True)
 mux(path,y,name)
 dest=str(o/(name+'.mp4'))
 raw=subprocess.check_output([exe,'-loglevel','error','-i',dest,'-map','0:a','-ar','24000','-f','f32le','-'])
 sound=hear(np.frombuffer(raw,dtype='<f4')[:len(y)])
 assert len(sound)==len(r)
 arrays.append(np.stack([r,visible,hear(y),sound]))
 results.append([name,len(r),*[int((r==a).all(1).sum()) for a in [visible,hear(y),sound]]])
 print(results[-1],flush=True)
with open(o/'trials.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['trial','frames','visual_match','before_aac','after_aac']);w.writerows(results)
allnotes=np.concatenate(arrays,axis=1);np.save(o/'pitch_sets.npy',allnotes)
print(np.array([r[1:] for r in results]).sum(0))
for n in range(4):
 ix=allnotes[0].sum(1)==n
 print(n,ix.sum(),(allnotes[0,ix]==allnotes[-1,ix]).all(1).sum())
