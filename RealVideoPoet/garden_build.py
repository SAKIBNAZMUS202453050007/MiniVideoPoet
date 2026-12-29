import json,base64,io,re
from pathlib import Path
from PIL import Image
n=json.load(open('Alpine.ipynb'))
a,b,c=n['cells']
a['source']=['# Hanfu garden | Image to video and continuation\nWan 2.2 TI2V 5B, T4 x2. Two sequential passes share one endpoint. Watercolor is a separate optical-flow filter.']
s=''.join(b['source'])
i=s.index('"""')+3
buf=io.BytesIO()
Image.open('Hanfu.png').convert('RGB').save(buf,'JPEG',quality=94,optimize=True)
b['source']=(s[:i]+base64.b64encode(buf.getvalue()).decode()+s[s.index('"""',i):]).replace('Alpine.jpg','Hanfu.jpg').splitlines(True)
w=''.join(c['source']).split('"""')[1]
w=re.sub("prompt='.*'", "prompt='Continuous realistic tracking shot from behind. A single adult woman in an ivory and pale jade Chinese Hanfu with trailing rose ribbons walks steadily away along the winding stone path of a Suzhou garden. Her heels lift alternately with each natural step, feet planted between strides. Her sleeves swing softly, the pleated skirt sways around the ankles. The camera follows at walking pace, keeping her whole figure in view, her back towards us. A few peach petals drift down. Gentle ripples in the pond. Stable red pavilion, stone bridge and warm spring morning light, fine embroidery, crisp detail.'",w)
w=re.sub("negative='.*'", "negative='cuts, frozen pose, zoom, face turn, walking backwards, sliding feet, extra limbs, duplicates, costume change, crowd, blur, camera shake, warping, text, watermark'",w)
w=w.replace("'Alpine.jpg'","'Hanfu.jpg' if k==0 else 'GardenAnchor.png'").replace('manual_seed(814)','manual_seed(814+k)').replace("'Alpine.mp4'","'Garden%d.mp4'%k").replace(" assert len(frames)==61"," assert len(frames)==61\n Image.fromarray((frames[-1]*255).round().astype('uint8')).save('GardenAnchor.png')")
compile(w,'worker','exec')
c['source']=('worker='+repr(w)+'\nwanrun("k=0"+worker)\ndisplay(Video("Garden0.mp4",embed=True))').splitlines(True)
def cell(code):
 n['cells'].append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=code.splitlines(True)))
cell('''wanrun("k=1"+worker)
import cv2 as cv
sys.path.insert(0,d)
import imageio_ffmpeg as ff
writer=ff.write_frames('Garden10.mp4',(1280,720),fps=12,codec='libx264',quality=9,macro_block_size=1)
writer.send(None)
for k in range(2):
 cap=cv.VideoCapture('Garden%d.mp4'%k)
 assert cap.get(7)==61
 for j in range(61):
  ok,f=cap.read()
  assert ok
  if k==1 and j==0:continue
  if k==1 and j==60:continue
  writer.send(cv.cvtColor(f,cv.COLOR_BGR2RGB).tobytes())
 cap.release()
writer.close()
assert cv.VideoCapture('Garden10.mp4').get(7)==120
display(Video('Garden10.mp4',embed=True))
''')
style=Path('alpine_style.py').read_text().split("if __name__")[0].replace("Path('Kaggle_output')","Path('.')").replace('Alpine.mp4','Garden10.mp4').replace('Alpine','Garden').replace('61','120').replace('riderless horse','Hanfu')
cell(style+"\nrender()\ndisplay(Video('Garden_Watercolor.mp4',embed=True))")
for cell in n['cells'][1:]:
 cell.update(outputs=[],execution_count=None)
 compile(''.join(cell['source']),'cell','exec')
path=Path('HanfuGarden.ipynb');path.write_text(json.dumps(n))
print(path.stat().st_size);assert path.stat().st_size<990000
