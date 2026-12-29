from pathlib import Path
import cv2 as c,json
from PIL import Image
for k in ('gru','lstm'):
 for name in ('Basketball','IceDancing','Kayaking','PlayingCello'):
  p=Path(f'samples/{k}_{name}.mp4')
  v=c.VideoCapture(str(p));frames=[]
  while True:
   ok,f=v.read()
   if not ok:break
   frames.append(Image.fromarray(f[:,:,::-1]))
  assert len(frames)==12
  frames[0].save(p.with_suffix('.gif'),save_all=True,append_images=frames[1:],duration=167,loop=0)
p=Path('studio.html')
s=p.read_text(encoding='utf8')
if 'value="gru"' not in s:
 s=s.replace('<option value="reference">','<option value="gru">GRU</option><option value="lstm">LSTM</option><option value="reference">').replace("'videopoet','reference'","'videopoet','gru','lstm','reference'").replace('The four small models','The six small models')
 p.write_text(s,encoding='utf8')
p=Path('studio.py')
s=p.read_text(encoding='utf8').replace("KINDS+['reference']","KINDS+['gru','lstm','reference']").replace('four models','six models')
compile(s,'studio.py','exec');p.write_text(s,encoding='utf8')
