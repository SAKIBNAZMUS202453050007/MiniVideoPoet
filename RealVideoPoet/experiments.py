from pathlib import Path
import sys,cv2,numpy as np,subprocess
sys.path.insert(0,'vendor')
import imageio_ffmpeg
page="""<!doctype html><meta charset=utf-8><title>MiniVideoPoet | Experiments</title><style>body{margin:5% auto;width:92%;max-width:1024px;background:#101820;color:#f5f4ed;font:17px/1.5 system-ui}h1{font-size:42px}h2{margin-top:54px}video,img{width:100%;border-radius:10px}a{color:#9fdfcf}p{color:#c5d1d7}article{margin:26px 0 48px}</style><h1>MiniVideoPoet</h1><p>Local experiment viewer · HD examples and controlled music studies</p>"""
for name,title,desc in [
('TrioLab/SailMusic','Golden hour | Music to motion','Procedural ocean and sailboat at 1080p. Audio level controls simulation time.'),
('TrioLab/SailForecast','Audio and video continuation','A two-second input supplies the mast location and the audio motif. Four more seconds use procedural motion and audio repetition.'),
('TrioLab/Chamber_edit10','Chamber trio | Ten-second edit','Two existing takes with music. No new Wan generation.'),
('Kaggle_output/Lake49_native','Text to video','Native landscape sample'),
('Kaggle_output/KobeWalk','Image to video','Night walk'),
('Kaggle_output/Extended','Video continuation','Extension experiment'),
('Kaggle_output/Restored','Restoration','Repair experiment'),
('Kaggle_output/Alpine_Watercolor','Stylization','Watercolor treatment'),
('Kaggle_output/Foley','Foley','Sound design example'),
('TrioLab/MusicDriven','Audio-controlled timing','Audio attacks and level control interpolation of a fixed Wan performance. No new poses are predicted.'),
('TrioLab/MotionScore','Video to music','Motion in three manually selected regions triggers instrument samples. Pitch is arranged.'),
('TrioLab/Continuation','Music continuation','Two seconds of input, then two seconds of rule-based variation. The visual basis includes the entire performance.'),
('TrioLab/Trio2_audio','Chamber trio','Image and text generation with music added afterwards.')]:
 p=Path(name+'.mp4');v=cv2.VideoCapture(str(p));n=0
 while v.grab():n+=1
 print(name,n,v.get(5))
 assert n>0
 if name.startswith('TrioLab'):
  x=np.frombuffer(subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-i',str(p),'-vn','-ar','24000','-ac','1','-f','f32le','-']),'<f4')
  assert x.std()>.001 and abs(len(x)/24000-n/v.get(5))<.1
 page+=f'<article><h2>{title}</h2><video controls preload="metadata" src="{p.as_posix()}"></video><p>{desc} &middot; {n/v.get(5):.2f} s</p></article>'
page+='<h2>Four local video decoders</h2><p>These measurements refer to the small trained decoders. The HD examples above are separate experiments. Matrices compare visual token predictions.</p>'
for folder in ['Separate_Graphs','Confusion_Matrices']:
 for p in sorted(Path(folder).glob('*.png')):
  assert cv2.imread(str(p)) is not None
  page+=f'<h3>{p.stem.replace("_"," ")}</h3><a href="{p.as_posix()}"><img loading="lazy" src="{p.as_posix()}"></a>'
Path('Experiments.html').write_text(page,encoding='utf8')
