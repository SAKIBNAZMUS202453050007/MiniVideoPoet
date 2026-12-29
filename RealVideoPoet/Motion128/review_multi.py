import numpy as np,cv2 as cv,json,zipfile,docx,torch
from torch import nn
import torch.nn.functional as F
from pathlib import Path
from docx.shared import Pt,Cm
import matplotlib.pyplot as plt
o=Path('multi');o.mkdir(exist_ok=True)
file='Motion128_bundle.zip'
z=zipfile.ZipFile(file)
assert z.testzip()==None and all(Path(f).name==f for f in z.namelist())
z.extractall(o)
assert json.loads(Path('results/split.json').read_text())==json.loads((o/'split.json').read_text())
exec(Path('train128.py').read_text(encoding='utf-8-sig').split('net=Motion128')[0])
for f in ['motion128.pt','motion128_multi.pt']:
 state=torch.load(o/f,map_location='cpu',weights_only=True)
 Motion128().load_state_dict(state['model'])
 print(f,state['step'])
data=np.load(o/'per_clip.npz')
q,m=data['psnr'],data['motion']
assert q.shape==(3,96,10) and m.shape==(4,96,10) and np.isfinite(q).all() and np.isfinite(m).all()
v=cv.VideoCapture(str(o/'multistep.mp4'))
assert sum(v.grab() for _ in range(61))==60
im=cv.imread(str(o/'multi_preview.png'))
cv.imwrite(str(o/'check.jpg'),cv.resize(im,(512,864),interpolation=cv.INTER_AREA))
delta=(q[2]-q[1]).mean(1)
rng=np.random.default_rng(11)
low,high=np.quantile(rng.choice(delta[32:],(10000,64),replace=True).mean(1),[.025,.975])
print(q.mean((1,2)),q[:,32:].mean((1,2)),m.mean((1,2)),low,high,delta[32:].mean(),(delta[32:]>0).sum())
print(q.mean(1)[:,[0,9]])
fig,ax=plt.subplots(figsize=(7,3.4))
s=np.sort(delta[32:])
ax.bar(range(1,65),s,color=np.where(s>0,'#167568','#b66032'));ax.axhline(0,lw=.7,color='black')
ax.set(xlabel='Validation clips ordered by change',ylabel='PSNR change (dB)');ax.spines[['top','right']].set_visible(False);fig.tight_layout();fig.savefig(o/'Change.png',dpi=210)
d=docx.Document('../CourseWork/MiniVideoPoet_Motion128.docx')
a=next(p for p in d.paragraphs if p.text.startswith('B.7 '))
def add(t,cap=False):
 z=a.insert_paragraph_before(t);z.paragraph_format.line_spacing=1.15 if cap else 1.5
 for r in z.runs:r.font.name='Times New Roman';r.font.size=Pt(11 if cap else 12);r.italic=cap
 return z
def pic(f,t,w=14):
 z=a.insert_paragraph_before();z.alignment=1;z.paragraph_format.keep_with_next=True;z.add_run().add_picture(str(o/(f+".png")),width=Cm(w))
 add(t,True)
add('B.6.18 Training Motion128 on its own forecasts').style='Heading 3'
add('The original training loss measured only the next frame. During a longer forecast, the model instead receives its own imperfect predictions. We tested whether four consecutive training predictions could reduce this mismatch. Kaggle version 2 reproduced the 928/96 split exactly. The new baseline run selected update 1,800 and reached 21.47 dB over ten steps. The earlier version reached 21.40 dB. We use the rerun as the paired baseline because it supplied the starting weights.')
add('Each batch contained 12 six-frame windows. The first two frames initialized the forecast. We fed back each predicted image without detaching it, so gradients passed through all four predictions. The objective averaged log(MSE + 0.0004) plus twice the previous pixel and gradient loss. AdamW started at 0.00007 with cosine decay over 800 additional updates. Mean ten-step PSNR on the first 32 validation clips selected update 700. The remaining 64 clips provide a diagnostic comparison. All 96 had already informed baseline selection, so neither subset is an independent test set.')
pic('Forecast','Figure M7. Mean PSNR by horizon on all 96 clips. Repetition, one-step training and four-step training averaged 21.43, 21.47 and 21.38 dB respectively. The curves overlap closely.')
add('Four-step training improved the ten-frame mean on 48 of 64 diagnostic clips. The median paired gain was 0.10 dB, but the mean was −0.17 dB. The largest decline was 12.79 dB on a nearly static example where repeating the last image already achieved 67.64 dB. We kept this clip in the analysis. A paired percentile bootstrap over the 64 clips (10,000 resamples) gave a descriptive 95% interval from −0.64 to +0.10 dB for the mean change.')
pic('Change','Figure M8. Differences in ten-step PSNR between four-step and one-step training, sorted by clip. Negative bars favor one-step training.')
pic('Motion','Figure M9. Mean absolute change between consecutive frames, including the transition from observed input to the first prediction. On a 0–255 scale, change rose from 0.20 to 0.55, compared with 7.80 in the reference footage. Pixel change also captures flicker.')
add('The model still tends to preserve the last pose. In the door example, the reference arm moves farther than either forecast. We retain the one-step checkpoint for mean PSNR and keep the four-step checkpoint as a separate experiment. Future evaluation should include motion-rich clips held out before any checkpoint selection.')
pic('multi_preview','Figure M10. Prediction step five for the first six diagnostic clips. From left to right, reference, repeated input, one-step training and four-step training. The panels enlarge 128 × 128 frames for inspection.',9.6)
p='../CourseWork/MiniVideoPoet_MultiStep.docx';d.save(p)
print(len(docx.Document(p).inline_shapes),zipfile.ZipFile(p).testzip())
with zipfile.ZipFile('Motion128_MultiStep.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in o.iterdir():
  if f.is_file():z.write(f,f.name)
print(zipfile.ZipFile('Motion128_MultiStep.zip').testzip())
