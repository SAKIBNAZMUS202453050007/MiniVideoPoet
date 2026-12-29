import csv,docx,zipfile,json,numpy as np,io
from PIL import Image
from docx.shared import Pt,Cm
from docx.oxml.ns import qn
from pathlib import Path
d=docx.Document('CourseWork/MiniVideoPoet_Gesture_Study.docx')
def at(s):return next(x for x in d.paragraphs if x.text.startswith(s))
def para(s,cap=False):
 z=a.insert_paragraph_before(s);z.paragraph_format.line_spacing=1.15 if cap else 1.5
 for r in z.runs:r.font.name='Times New Roman';r.font.size=Pt(11 if cap else 12);r.italic=cap
 return z
def chart(name,caption):
 z=a.insert_paragraph_before();z.alignment=1;z.paragraph_format.keep_with_next=True
 z.add_run().add_picture('StyleStudy/'+name+'.png',width=Cm(15))
 para(caption,True)
a=at('A.7.2 ')
rows=list(csv.DictReader(open('SixModels/comparison.csv')))
para('Table R1. Six decoders on the shared evaluation set. Accuracy refers to visual tokens. Time is the median of five runs in seconds.',True).paragraph_format.keep_with_next=True
table=d.add_table(rows=7,cols=7);table.style='Table Grid'
for j,w in enumerate([3.6,2,2,2,2,2,1.8]):table.columns[j].width=Cm(w)
for i,row in enumerate([['Decoder','Val. loss','Acc. %','CLIP','SSIM','R3D','Time']]+[[r['model']]+[f'{float(r[k]):.{n}f}' for k,n in zip(['validation','accuracy','clip','ssim','r3d','median'],[3,2,4,3,2,2])] for r in rows]):
 for j,val in enumerate(row):
  c=table.cell(i,j);c.width=table.columns[j].width;z=c.paragraphs[0];z.paragraph_format.line_spacing=1.1
  r=z.add_run(val);r.font.name='Times New Roman';r.font.size=Pt(10);r.bold=i==0
a._p.addprevious(table._tbl)
a=at('B.6.5 ')
para('To reduce flicker, we tracked the color difference between the painted and source frames. Dense inverse search aligned the previous difference map with the current frame. Its weight was at most 0.65 and decreased exponentially when the aligned source colors disagreed. This let newly visible regions rely more on the current prediction.')
para('We decoded both exports and used a separate Farnebäck flow estimate on the source at 640 × 360. We measured mean absolute channel differences after alignment where the source error was below 12 on a 0–255 scale. Across 60 transitions, 88.9% of pixels qualified on average. Mean error fell from 8.78 to 5.73 (34.8%). Mean color difference from the source also fell slightly, from 21.70 to 20.95. Some smoothing may therefore contribute to the lower score.')
chart('Kobe','Figure S1. Motion-compensated error on the 61-frame Kobe Walk clip. Lower values indicate less variation in aligned regions.')
a=at('B.7 ')
para('Applying the same temporal filter to the forecast required no additional training. We scored only the 12 transitions ending in predicted frames, including the boundary after the 36 observed frames. The unstyled forecast supplied the alignment field. Mean error fell from 4.87 to 2.95 (39.4%) over an average of 98.0% of pixels. This measures stability of the edit relative to the forecast. It does not measure how closely the forecast matches actual future movement.')
chart('Chain','Figure S2. Styling the predicted second of Kobe Walk. This pipeline combines separate models and does not establish zero-shot generalization by a single checkpoint.')
dest='CourseWork/MiniVideoPoet_Style_Study.docx';d.save(dest)
v=docx.Document(dest)
for x in v._element.xpath('.//a:blip'):Image.open(io.BytesIO(v.part.related_parts[x.get(qn('r:embed'))].blob)).verify()
print(len(v.inline_shapes),len(v.tables),zipfile.ZipFile(dest).testzip())
print({k:np.mean(x) for k,x in json.load(open('Experiments/forecast.json')).items()})
with zipfile.ZipFile('StyleStudy/Results.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in [*Path('StyleStudy').glob('*.*'),Path('style_study.py'),Path('verify_style.py'),Path('SixModels/comparison.csv')]:
  if f.suffix!='.zip':z.write(f)
