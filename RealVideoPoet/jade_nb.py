import json,base64,ast,re,cv2 as cv,sys,subprocess
from pathlib import Path
nb=json.loads(Path('HanfuGarden_SingleT4.ipynb').read_text(encoding='utf8'))
cells=nb['cells'][:4]
nb['cells']=cells
def put(i,s):
 cells[i]['source']=s.splitlines(True)
 if i:
  compile(s,'cell','exec');cells[i].update(outputs=[],execution_count=None)
def get(i):return ''.join(cells[i]['source'])
put(0,'# Jade Lake | Guzheng performance\nRun in order on a fresh Colab GPU. Two Wan 2.2 image-to-video passes. The original synthetic score follows local motion peaks within 65 ms. This is post-scoring, without finger-level note recognition.')
s=get(1)
put(1,'import base64\nfrom pathlib import Path\nPath("Jade.png").write_bytes(base64.b64decode("'+base64.b64encode(Path('TrioLab/Guzheng.png').read_bytes()).decode()+'"))\n'+s[s.index('# Wan HD'):])
worker=ast.literal_eval(ast.parse(get(2)).body[0].value)
worker=re.sub('prompt=.*','''prompt="Locked camera, medium view of a single adult Chinese musician in jade hanfu playing a guzheng by a lake. Her right fingertips alternately pluck the strings with small crisp movements, left fingertips press gently to bend notes. Wrists relax between phrases. Calm breathing, natural blink, eyes focused downwards. A few pink petals fall. Preserve her face, hairpin, costume, string bridges and composition throughout."''',worker)
worker=re.sub('negative=.*','''negative="deformed fingers, fused hands, extra digits, blurry face, disappearing strings, camera motion, zoom, cuts, sudden gestures, frozen pose, text, watermark"''',worker)
put(2,'worker='+repr(worker)+'\nwanrun("k=0"+worker)\ndisplay(Video("Jade0.mp4",embed=True))'.replace('Garden','Jade'))
put(2,get(2).replace('Hanfu.jpg','Jade.png').replace('Garden','Jade').replace('alpine.pt','jade.pt').replace('walk_latent','jade_latent'))
end=Path('TrioLab/jade_score.py').read_text(encoding='utf-8-sig')+'''
import subprocess
cap=cv.VideoCapture('Jade10.mp4')
motion=[0.]
prev=None
for i in range(120):
 ok,f=cap.read()
 assert ok
 v=cv.cvtColor(f[450:602,315:504],cv.COLOR_BGR2GRAY)
 if prev is not None:motion.append(float(cv.absdiff(v,prev).mean()))
 prev=v
cap.release()
aligned=[]
for t,n in notes:
 if n==50 and t>8:aligned.append((aligned[-1][0]+.04,n));continue
 k=round(t*12)
 peak=max(range(k-1,k+2),key=lambda j:motion[j])
 aligned.append((t+float(np.clip((peak-.5)/12-t,-.065,.065)),n))
play(aligned,'JadeAligned.wav')
subprocess.run([ff.get_ffmpeg_exe(),'-v','error','-y','-i','Jade10.mp4','-i','JadeAligned.wav','-map','0:v','-map','1:a','-c:v','copy','-c:a','aac','-b:a','192k','-movflags','+faststart','JadeLake.mp4'],check=True)
display(Video('JadeLake.mp4',embed=True))
'''
put(3,get(3).replace('Garden','Jade')+'\n'+end)
Path('TrioLab/JadeLake_Colab.ipynb').write_text(json.dumps(nb),encoding='utf8')
sys.path.insert(0,'vendor')
import imageio_ffmpeg as ff
import os,tempfile
path=str(Path('TrioLab/JadeLake_preview.mp4').resolve())
with tempfile.TemporaryDirectory() as d:
 os.chdir(d)
 display=Video=lambda *args,**kwargs:None
 exec(end.replace("'Jade10.mp4'",repr(path)))
 os.chdir(Path(path).parent)
v=cv.VideoCapture(path);assert v.get(5)==24
assert all(v.read()[0] for _ in range(240)) and not v.read()[0]
a=np.frombuffer(subprocess.check_output([ff.get_ffmpeg_exe(),'-v','error','-i',path,'-vn','-ac','1','-ar','24000','-f','f32le','-']),'<f4')
print(len(a)/24000,a.std(),len(aligned))
