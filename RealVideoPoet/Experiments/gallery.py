from pathlib import Path
import cv2 as cv,sys,subprocess,json,zipfile
sys.path.insert(0,'vendor')
import imageio_ffmpeg as ff
o=Path('Experiments')
titles=['Audio to animated keys','Silent keys to synthesized sound','Learned melody continuation','Kobe Walk in paint','Mechanical finger study','Walking forecast','Forecast to painted video']
details=['Single notes, fixed half-second intervals. Each frame is rendered from detected pitch.','The silent keyboard is the only input. A damped string synthesizer renders the detected keys.','Four initial notes followed by twelve sampled from a GRU trained on Bach melody windows.','Rain Princess neural style transfer blended with source detail.','Five articulated actuators follow the generated melody. This is a mechanical prototype.','The first three seconds are input. The last second uses flow and a learned motion estimate.','The output of experiment 6 passes directly into the frozen style model. No joint training.']
html="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Motion studies</title><style>body{font:17px/1.5 system-ui;background:#0d141b;color:#eef6fa;margin:5vw auto;width:90%;max-width:1140px}h1{font:48px Georgia}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(400px,100%),1fr));gap:32px}video{width:100%;border-radius:9px}p{color:#b4cad7}small{color:#73d6bb;letter-spacing:2px}h2{font-size:21px}</style><small>MINIVIDEOPOET &nbsp; / &nbsp; LOCAL EXPERIMENTS</small><h1>Sound and motion</h1><main>"""
files=sorted(o.glob('0*.mp4'));assert len(files)==7
for i,p in enumerate(files):
 v=cv.VideoCapture(str(p));n=0;fps=v.get(5)
 while True:
  ok,a=v.read()
  if not ok:break
  assert a.shape==(720,1280,3);n+=1
  if n==24:cv.imwrite(str(p.with_suffix('.jpg')),cv.resize(a,(640,360)))
 assert n==[192,192,192,61,192,48,48][i]
 r=subprocess.run([ff.get_ffmpeg_exe(),'-hide_banner','-i',str(p),'-f','null','-'],capture_output=True,check=True)
 sound=b'Audio:' in r.stderr;assert sound==(i in [0,1,2,4])
 print(p,n,fps,sound,flush=True)
 html+=f'<article><small>0{i+1} &nbsp; / &nbsp; {n/fps:.1f} S &nbsp; / &nbsp; {"AUDIO" if sound else "SILENT"}</small><h2>{titles[i]}</h2><video controls playsinline preload="none" poster="{p.stem}.jpg" src="{p.name}"></video><p>{details[i]}</p></article>'
(o/'index.html').write_text(html+'</main>',encoding='utf8')
with zipfile.ZipFile(o/'MotionStudies.zip','w',8) as z:
 for p in files+[p.with_suffix('.jpg') for p in files]+list(o.glob('*.json'))+[o/'index.html']:z.write(p,p.name)
