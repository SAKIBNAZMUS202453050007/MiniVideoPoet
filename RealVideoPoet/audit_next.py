import docx,numpy as np,hashlib,zipfile,io,csv
from PIL import Image
from pathlib import Path
from docx.oxml.ns import qn
d=docx.Document('CourseWork/MiniVideoPoet_MultiStep.docx')
pics=set()
for x in d._element.xpath('.//a:blip'):
 b=d.part.related_parts[x.get(qn('r:embed'))].blob
 Image.open(io.BytesIO(b)).verify()
 pics.add(hashlib.sha256(b).hexdigest())
print(len(pics),'unique')
r=list(csv.DictReader(open('SixModels/comparison.csv')))
with open('CourseWork/Verified_scores.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['decoder','correct','total','token_accuracy_percent','matches_summary','matrix_image_in_report'])
 for i,n in enumerate(['gpt','llama','multimodal','videopoet','gru','lstm']):
  folder=Path('SixModels' if i>=4 else 'Confusion_Matrices')
  m=np.loadtxt(folder/(n+'_512.csv'),delimiter=',',skiprows=int(i<4),dtype=int)
  if i<4:m=m[:,1:]
  acc=100*m.trace()/m.sum()
  row=[n,m.trace(),m.sum(),round(acc,4),abs(acc-float(r[i]['accuracy']))<1e-5,hashlib.sha256((folder/(n+'.png')).read_bytes()).hexdigest() in pics]
  print(row);w.writerow(row)
a=np.load('Motion128/multi/per_clip.npz');q=a['psnr'][:,32:].mean(2);m=a['motion'][:,32:].mean(2)
g=np.array_split(np.argsort(m[0]),4)
with open('CourseWork/Motion_breakdown.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['motion_quartile','clips','repeat_db','one_step_db','multi_db','reference_motion','one_step_motion','multi_motion','multi_beats_one'])
 for i,b in enumerate(g):
  row=[i+1,len(b),*q[:,b].mean(1).round(4),*m[[0,2,3]][:,b].mean(1).round(4),int((q[2,b]>q[1,b]).sum())]
  w.writerow(row);print(' '.join(map(str,row)))
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(7.4,3.8))
for k,lab,col in zip([0,2,3],['Reference','One-step training','Four-step training'],['#35586d','#bd7339','#21806c']):
 t=[m[k,b].mean() for b in g]; bars=ax.bar(np.arange(4)+([0,2,3].index(k)-1)*.26,t,.25,label=lab,color=col);ax.bar_label(bars,fmt='%.2f',fontsize=8,padding=2)
ax.set_xticks(range(4),['Q1 · least motion','Q2','Q3','Q4 · most motion']);ax.legend(frameon=False,ncol=3,fontsize=9);ax.set_ylim(0,m[0,g[3]].mean()*1.28);ax.spines[['top','right']].set_visible(False);ax.set_ylabel('Mean absolute pixel change (0–255)');fig.tight_layout();fig.savefig('CourseWork/Motion_quartiles.png',dpi=220)
from docx.shared import Pt,Cm
def at(prefix):return next(p for p in d.paragraphs if p.text.startswith(prefix))
def para(t,cap=False):
 z=anchor.insert_paragraph_before(t);z.paragraph_format.line_spacing=1.15 if cap else 1.5
 for r in z.runs:r.font.name='Times New Roman';r.font.size=Pt(11 if cap else 12);r.italic=cap
 return z
def pic(fn,label,width):
 z=anchor.insert_paragraph_before();z.alignment=1;z.paragraph_format.keep_with_next=True;z.add_run().add_picture(fn,width=Cm(width))
 para(label,True)
anchor=at('Part B')
para('A.7.5 Recurrent token errors').style='Heading 3'
para('Each decoder made 487,936 predictions under teacher forcing. The full 512 × 512 confusion matrices give 54,172 correct tokens for GRU and 49,866 for LSTM. The displays group less frequent tokens under Other. The aggregate cell includes different token identities and must not be counted as exact matches.')
for i,n in enumerate(['gru','lstm']):pic('SixModels/'+n+'.png',f'Figure R{11+i}. {n.upper()} predictions as percentages within each true token row. Columns show predicted visual tokens.',11.2)
anchor=at('B.7 ')
p=at('Four-step training improved')
for r in p.runs:r.text=r.text.replace('a nearly static example','an example with nine nearly static steps followed by a large final change')
para('B.6.19 Forecasts grouped by reference motion').style='Heading 3'
para('We ranked 64 diagnostic clips by mean absolute frame-to-frame pixel change in the reference and divided them into four groups of 16. This exploratory analysis uses reference motion only for reporting. Pixel change includes camera motion and cuts. For example, the largest PSNR decline occurred on a clip whose final change was 69.89 intensity levels after nine steps below 0.002.')
para('In the highest-motion group, four-step training outperformed one-step training on 15 of 16 clips, averaging 15.81 versus 15.68 dB. Yet its mean pixel change was only 0.89 against 15.81 in the source footage. The modest PSNR gain therefore coexists with substantial underprediction of motion. A follow-up should distinguish abrupt transitions from continuous action and measure displacement on a fresh test split.')
pic('CourseWork/Motion_quartiles.png','Figure M11. Reference and predicted pixel change by motion quartile. Each group contains 16 clips. Four-step training increased change in every group.',15)
dest='CourseWork/MiniVideoPoet_Audited_Full.docx';d.save(dest)
print(len(docx.Document(dest).inline_shapes),zipfile.ZipFile(dest).testzip())
