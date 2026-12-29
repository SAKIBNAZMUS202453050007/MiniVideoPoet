from pathlib import Path
import numpy as np,cv2 as cv,json,zipfile,docx
from docx.shared import Cm,Pt
from skimage.metrics import structural_similarity
import matplotlib.pyplot as plt
o=Path('DirectStudy')
def small(x):return cv.resize(cv.cvtColor(x,6),(640,360),interpolation=cv.INTER_AREA)
stats={}
for k in ('Hybrid','Flow','TokenDetail','Comparison'):
 v=cv.VideoCapture(str(o/(k+'.mp4')));ref=cv.VideoCapture('Kaggle_output/KobeWalk.mp4')
 assert v.get(5)==12
 res=[]
 for i in range(61):
  ok,a=v.read();b=ref.read()[1];assert ok
  if i%4 and k!='Comparison':res.append([cv.PSNR(a,b),structural_similarity(small(a),small(b),data_range=255)])
  if k=='Flow' and i==30:cv.imwrite(str(o/'Best.jpg'),a)
 assert not v.grab();v.release();ref.release()
 if res:stats[k]=np.mean(res,0).tolist()
print(stats,flush=True)
(o/'decoded.json').write_text(json.dumps(stats,indent=2))
a=np.load(o/'compare.npz')
fig,ax=plt.subplots(figsize=(7.1,3.4))
for i,(k,label,col) in enumerate([('near','Nearest anchor','#878c92'),('old','Recursive','#c05e36'),('new','Direct','#166770')]):
 v=(a[k]==a['truth']).reshape(54,3,3,64).mean((0,1,3))*100
 bars=ax.bar(np.arange(3)+(i-1)*.26,v,width=.25,label=label,color=col);ax.bar_label(bars,fmt='%.1f',fontsize=9,padding=2)
ax.set_xticks([0,1,2],['First quarter','Midpoint','Third quarter']);ax.set_ylim(0,60);ax.set_ylabel('Exact token matches (%)');ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False,ncol=3,loc='upper center');fig.tight_layout();fig.savefig(o/'quarter.png',dpi=220)
d=docx.Document('CourseWork/MiniVideoPoet_ZeroShot_Study.docx')
anchor=next(z for z in d.paragraphs if z.text.startswith('B.7 '))
def add(t,cap=False):
 z=anchor.insert_paragraph_before(t);z.paragraph_format.line_spacing=1.15 if cap else 1.5
 for r in z.runs:r.font.name='Times New Roman';r.font.size=Pt(11 if cap else 12);r.italic=cap
 return z
def fig(path,caption):
 z=anchor.insert_paragraph_before();z.alignment=1;z.paragraph_format.keep_with_next=True;z.add_run().add_picture(str(o/path),width=Cm(15))
 add(caption,True)
add('B.6.14 Direct prediction from observed endpoints').style='Heading 3'
add('To prevent an incorrect midpoint from influencing both neighboring predictions, we conditioned each missing frame directly on the same pair of observed endpoints. We added four logit units to the nearer endpoint at quarter positions and left midpoint scoring unchanged. We reused the frozen decoder and the 54 clips from the previous experiment, so this is an exploratory comparison.')
add('Across 486 hidden frames, exact token accuracy increased from 42.98% to 45.30%. Direct prediction beat recursive filling on 44 clips, lost on eight and tied on two. Nearest copying reached 45.12%. Against that baseline, direct prediction won on 28 clips and lost on 25, with one tie. The advantage came from the midpoint. At both quarter positions, copying remained stronger.')
fig('quarter.png','Figure Z3. Exact matches by position between observed frames. Each position includes 162 hidden frames.')
add('B.6.15 Retaining detail in Kobe Walk').style='Heading 3'
add('We retained every fourth frame of the 61-frame Kobe Walk clip. The 16 observed frames bracketed 45 hidden frames. We compared predictions before export using color PSNR at 1280 × 720 and grayscale SSIM at 640 × 360. Mean scores were 15.20 dB and 0.385 for recursive VQ decoding, 15.38 dB and 0.389 for direct VQ decoding, and 18.20 dB and 0.596 for nearest copying.')
add('Using predicted token choices to blend the two original images raised the scores to 18.75 dB and 0.603. Aligning those images with bidirectional optical flow before blending yielded 21.53 dB and 0.774. Flow with time-weighted blending alone performed best at 21.84 dB and 0.777. The sharpest output therefore relies on observed detail and motion alignment. It cannot predict beyond the last supplied frame.')
fig('Preview.jpg','Figure Z4. Hidden frame at index 30. The lower row shows the effect of aligning the source images before blending. The upper right shows the low-resolution decoder alone.')
p='CourseWork/MiniVideoPoet_Direct_Study.docx';d.save(p)
assert zipfile.ZipFile(p).testzip()==None
print(len(docx.Document(p).inline_shapes))
with zipfile.ZipFile(o/'Study.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in [*o.glob('*.*'),Path('direct_study.py'),Path('restore_study.py'),Path('direct_report.py')]:
  if f.suffix!='.zip':z.write(f)
