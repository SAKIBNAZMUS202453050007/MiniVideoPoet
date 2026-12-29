import json,base64,cv2,sys,subprocess
from pathlib import Path
sys.path.insert(0,'vendor')
import imageio_ffmpeg as ff
enc=lambda x:base64.b64encode(x).decode()
assets={'cover.jpg':enc(cv2.imencode('.jpg',cv2.resize(cv2.imread('Duet/cover.png'),(1280,720),interpolation=cv2.INTER_AREA),[1,92])[1])}
for k,o in zip(['piano','violin','guitar-acoustic'],[4,5,3]):
 for note in 'CEGA':
    n=k+note+str(o)+'.mp3'
    assets[n]=enc(subprocess.check_output([ff.get_ffmpeg_exe(),'-loglevel','error','-i','Duet/notes/'+n,'-t','1.75','-ac','1','-ar','24000','-b:a','96k','-f','mp3','-']))
cells=[]
def add(s,md=False):
 cells.append(dict(cell_type='markdown' if md else 'code',metadata={},source=s.splitlines(True),**({} if md else dict(execution_count=None,outputs=[]))))
add('# Chamber music | Piano, violin and acoustic guitar\nRun all on CPU. The first cell restores the cover and twelve short recordings. The second generates four videos from scratch. The final cells play the results. No GPU required.\n\n[Instrument samples](https://github.com/nbrosowsky/tonejs-instruments) · AI-generated still artwork · Original 8-second arrangement. This controlled visualizer uses known note templates at a fixed tempo.',True)
add('''from pathlib import Path
import sys, subprocess, base64
try:
    import imageio_ffmpeg
except ImportError:
    subprocess.check_call([sys.executable,'-m','pip','install','-q','imageio-ffmpeg'])
root=Path('Duet')
(root/'notes').mkdir(parents=True,exist_ok=True)
assets='''+repr(assets)+'''
for name,data in assets.items():
    ((root if name=='cover.jpg' else root/'notes')/name).write_bytes(base64.b64decode(data))
print('Inputs ready:', len(assets)-1, 'recorded notes and one cover image')''')
s=Path('duet.py').read_text().replace('cover.png','cover.jpg').replace("sys.path.insert(0,'vendor')",'').replace("print('input notes matched',np.mean(pred==seq[:,:n]))","print('Input notes matched:',(pred==seq[:,:n]).sum(),'of',pred.size)")
add(s+'''
from IPython.display import Video,display
import shutil
shutil.copyfile(first,'Kaggle_Trio.mp4')
print('Music demo complete. Preview below.')''')
for name,title in [('Audio_to_video','01 · Piano, violin and guitar | Audio to video'),('Duet','02 · Piano and violin'),('Video_to_audio','03 · Reconstructing audio from the highlighted notes'),('AV_continuation','04 · Continuing a two-second motif with fixed rules')]:
 add('### '+title,True)
 add("display(Video('Duet/"+name+".mp4',embed=True,width=720,html_attributes='controls playsinline preload=\"metadata\"'))")
for c in cells:
 if c['cell_type']=='code':compile(''.join(c['source']),'cell','exec')
Path('Music_Demo.ipynb').write_text(json.dumps(dict(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}},nbformat=4,nbformat_minor=4)))
print(Path('Music_Demo.ipynb').stat().st_size)
