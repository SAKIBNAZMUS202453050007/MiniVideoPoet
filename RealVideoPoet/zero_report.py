from pathlib import Path
import docx,zipfile,cv2,numpy as np,json,hashlib
from docx.shared import Cm,Pt
o=Path('ZeroShot')
for name,n in [('examples',52),('one_decoder',12)]:
 v=cv2.VideoCapture(str(o/(name+'.mp4')))
 assert sum(v.grab() for _ in range(n+1))==n;v.release()
a=np.load(o/'test.npz');b=np.load(o/'tokens.npz')
assert not np.intersect1d(a['ids'],b['idx']).size
assert hashlib.sha256(Path('videopoet.pt').read_bytes()).hexdigest()==json.loads((o/'scores.json').read_text())['checkpoint']
d=docx.Document('CourseWork/MiniVideoPoet_Style_Study.docx')
anchor=next(p for p in d.paragraphs if p.text.startswith('B.7 '))
def para(t,cap=False):
 z=anchor.insert_paragraph_before(t);z.paragraph_format.line_spacing=1.15 if cap else 1.5
 for r in z.runs:r.font.name='Times New Roman';r.font.size=Pt(11 if cap else 12);r.italic=cap
 return z
def fig(f,w,t):
 z=anchor.insert_paragraph_before();z.alignment=1;z.paragraph_format.keep_with_next=True;z.add_run().add_picture(str(o/f),width=Cm(w));para(t,True)
para('B.6.12 Composing tasks with one frozen decoder').style='Heading 3'
para('We passed visual tokens directly between tasks to avoid repeated video compression. One frozen videopoet.pt decoder received a Kobe image through the fixed VQ codec and a stored walking embedding. The first four frames included the observed image. Four continuation calls added two frames each. For the final four frames we withheld the right half of each token grid and predicted it from the left halves. No style network, super-resolution model or motion adapter participated. The checkpoint digest was unchanged. Each constituent task appeared in training, but the sequence of tasks was composed at inference time.')
fig('chain.jpg',10,'Figure Z1. Frames 4, 9 and 12. The last column shows completion for the later frames. The generated walker loses definition before the completion step.')
para('B.6.13 Temporal interpolation without task-specific training').style='Heading 3'
para('The training schedule lacked a temporal interpolation objective. We ran the same image-conditioned decoder from each endpoint toward a common missing frame. At each token location we summed the two logit vectors and reused the chosen prefix in both passes. Free decoding allowed any token. Restricted decoding chose between the two endpoint tokens at that location. The right endpoint was treated as a starting frame, so reverse dynamics were not learned explicitly.')
para('An exploratory set of 54 UCF101 and 10 walking validation clips motivated the restriction. The remaining 1,852 UCF101 validation clips supplied frames 1 and 3. We scored the 64 hidden tokens in frame 2. Free decoding matched 38.24%, restricted decoding 47.46%, copying the left frame 46.69% and copying the right 45.37%. The small gain over left copying is descriptive. These are previously used validation data, not an independent test set.')
para('For a second test on 54 of those clips, one per action, we supplied frames 1, 5, 9 and 13. We first inferred three midpoints and then six quarter points. The first pass matched 41.24% versus 39.76% for copying the earlier anchor. The second pass matched 43.84% versus 47.81% for nearest-anchor copying. Over all nine missing frames, the recursive decoder fell below nearest copying (42.98% versus 45.12%). The restriction cannot invent an unseen token at a location. Token accuracy alone does not establish realistic motion.')
fig('accuracy.png',15,'Figure Z2. Exact token matches on hidden frames only. Nearest copying breaks ties toward the earlier observed frame.')
dest='CourseWork/MiniVideoPoet_ZeroShot_Study.docx';d.save(dest)
print(len(docx.Document(dest).inline_shapes),zipfile.ZipFile(dest).testzip())
with zipfile.ZipFile(o/'Study.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in [*o.glob('*.*'),*[Path(s+'.py') for s in ['bridge','zero_chain','direct_chain','score_bridge','model','media','codec']],Path('videopoet.pt'),Path('vqvae64.pt'),Path('Chain/input.png'),Path('text_emb.npy'),Path('walking.npz'),Path('ucf128_info.json'),Path('codes64.npz')]:
  if f.suffix!='.zip':z.write(f)
print(zipfile.ZipFile(o/'Study.zip').testzip())
