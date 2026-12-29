from pathlib import Path
import cv2 as cv,json,numpy as np
p=Path('Sharp')
html="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Kobe | Detail recovery</title><style>body{background:#121922;color:#edf2ed;max-width:1000px;margin:4% auto;padding:0 4%;font:17px/1.55 system-ui}article{margin:54px 0}video,img{display:block;width:100%;border-radius:8px}a{color:#8ed8cf}h1{font-size:40px}strong{color:#ffd495}</style><h1>Kobe · Detail recovery</h1><p>Short local tests on one development shot. The frozen VideoPoet-style decoder supplies features to a motion adapter. A camera model reprojects original pixels. It cannot invent hidden objects or independent walking cycles.</p>"""
rows=[]
for task,title,count,offset,note in [('image','Animation',13,1,'A single source frame and 12 projected frames. Motion comes mostly from the virtual camera.'),('continue','Continuation',24,12,'One second observed, one second projected. The new method uses 12 frames of context. The decoder baseline uses two.'),('inpaint','Temporal repair',4,0,'The right half is restored using preceding intact frames and camera motion from the visible left. The original decoder has no preceding intact frames. Scores cover the right half only.')]:
 r=json.loads((p/(task+'.json')).read_text())
 def read(name):
  v=cv.VideoCapture(str(p/(name+'.mp4')));out=[]
  while True:
   ok,f=v.read()
   if not ok:break
   out.append(f)
  return out
 hd=read(task+'HD');orig=read(task+'_original')
 assert len(hd)==count and all(f.shape==(1080,1920,3) for f in hd)
 assert np.mean(cv.absdiff(hd[-1],hd[-2]))>.1
 i=r['compared_frames']-1
 row=np.hstack([cv.resize(orig[-1],(480,270)),cv.resize(hd[offset+i],(480,270),interpolation=cv.INTER_AREA)])
 rows.append(row)
 cv.imwrite(str(p/(task+'_compare.jpg')),row)
 html+=f'<article><h2>{title}</h2><p>{note}</p><video controls loop muted preload="metadata" src="{task}HD.mp4"></video><p>Original decoder (left) and detail-preserving output (right)</p><img src="{task}_compare.jpg"><p>Development SSIM at 768 × 432 over {i+1} matched frames · original {r["original"][1]} · still {r["freeze"][1]} · <strong>adapter {r["prediction"][1]}</strong></p><a href="{task}_original.mp4">Original output</a> · <a href="{task}.json">Measurements</a></article>'
 print(task,len(hd))
html+='<p>Different input access makes these system comparisons, not equal-input model rankings. HD exports retain pixels from the source. Metrics were calculated before the HD export. <a href="../examples/Credits.html">Source credits</a></p>'
(p/'index.html').write_text(html,encoding='utf8')
cv.imwrite(str(p/'comparison.jpg'),np.vstack(rows))
for filename in ('Experiments.html','Chain/index.html'):
 f=Path(filename);s=f.read_text(encoding='utf8');url='../Sharp/index.html' if '/' in filename else 'Sharp/index.html'
 if url not in s:f.write_text(s.replace('</h1>',f'</h1><p><a href="{url}">Kobe · Three 1080p detail recovery tests</a></p>',1),encoding='utf8')
