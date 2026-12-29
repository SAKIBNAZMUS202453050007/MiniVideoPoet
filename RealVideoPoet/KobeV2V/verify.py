import cv2 as c,numpy as np,sys,subprocess as sp,json
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'vendor'))
import imageio_ffmpeg as ff
paths=[D.parent/'Kaggle_output/KobeWalk.mp4',D/'BlueHour.mp4',D/'WinterWalk.mp4']
def verify(ps):
 caps=[c.VideoCapture(str(p)) for p in ps]
 for v in caps:assert v.get(5)==12 and v.get(7)==61
 samples=[];errors=[]
 for i in range(61):
  frames=[v.read()[1] for v in caps]
  assert all(f.shape==(720,1280,3) for f in frames)
  if i in [0,30,60]: samples.append(np.hstack([c.resize(f,(400,225),interpolation=c.INTER_AREA) for f in frames]))
  if i==30:c.imwrite(str(D/'WinterWalk.jpg'),frames[-1],[1,97])
  delta=c.absdiff(frames[0],frames[-1]).mean(axis=2)
  errors.append([float(delta[85:194,376:459].mean()),float(delta[75:160,862:940].mean()),float(delta.mean())])
 for v in caps:assert not v.read()[0];v.release()
 c.imwrite(str(D/'Compare.png'),np.vstack(samples))
 (D/'check.json').write_text(json.dumps({'input':paths[0].name,'outputs':[p.name for p in ps[1:]],'fps':12,'frames':61,'method':'Color grading and procedural particle rendering. No learned video editing.','mean_absolute_pixel_change_vs_source_fixed_regions_left_right_overall':np.mean(errors,axis=0).tolist()},indent=2))
verify(paths)
sp.run([ff.get_ffmpeg_exe(),'-loglevel','error','-y','-i',str(paths[0]),'-i',str(paths[2]),'-filter_complex','[0:v][1:v]hstack=inputs=2[v]','-map','[v]','-map','0:a?','-c:v','libx264','-pix_fmt','yuv420p','-crf','15','-preset','veryfast','-movflags','+faststart',str(D/'BeforeAfter.mp4')],check=True)
v=c.VideoCapture(str(D/'BeforeAfter.mp4'))
assert sum(1 for i in range(62) if v.read()[0])==61
