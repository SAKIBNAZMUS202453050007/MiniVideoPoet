import docx,zipfile
from docx.shared import Cm,Pt
from pathlib import Path
d=docx.Document('../CourseWork/MiniVideoPoet_Kobe_Updated.docx')
a=next(p for p in d.paragraphs if p.text.startswith('B.7 '))
def add(t,caption=False):
 z=a.insert_paragraph_before(t);z.paragraph_format.line_spacing=1.15 if caption else 1.5
 for r in z.runs:r.font.name='Times New Roman';r.font.size=Pt(11 if caption else 12);r.italic=caption
 return z
def fig(name,cap,width=14):
 z=a.insert_paragraph_before();z.alignment=1;z.paragraph_format.keep_with_next=True;z.add_run().add_picture('results/'+name+'.png',width=Cm(width))
 add(cap,True)
add('B.6.17 Motion128 on MSVD').style='Heading 3'
add('Can a model retain detail by predicting where the previous image moves? We trained a separate two-frame forecaster on the MSVD collection (Kaggle dataset chinmaybhangale/msvd-dataset). Of 1,970 video files, we selected 1,024 clips after shuffling with seed 2026 and allowing one clip per filename-derived source identifier. Each clip supplied 12 center crops at 128 × 128 from alternate frames. We reserved 96 clips for validation and used 928 for training. This split is specific to this experiment.')
add('A convolutional encoder receives the last image and its difference from the preceding image. It produces a 16 × 16 grid with three channels quantized to eight levels each. A three-layer, four-head Transformer predicts a displacement field and a color correction. The model samples the previous image to retain fine texture. Its 384,696 parameters were trained from scratch on one Kaggle Tesla T4 for 2,000 AdamW updates with batches of 16, an initial learning rate of 0.0004 and cosine decay. The loss combines absolute pixel error and spatial gradient error weighted by 0.2.')
fig('Loss','Figure M3. Training loss uses random three-frame windows and horizontal flips. Validation uses the first three frames of each reserved clip. The lowest recorded validation loss selected update 2,000.')
fig('PSNR','Figure M4. On the first forecast frame, Motion128 achieved 27.62 dB against 27.53 dB for repeating the last input. The validation clips also informed checkpoint selection.')
add('For ten-step evaluation, each prediction became the newest input. Mean PSNR across horizons and clips was 21.40 dB for Motion128 and 21.43 dB for repetition. The one-step gain did not persist on average. The six examples below show why sharp edges alone can be misleading. The model preserves much of the hand and food texture yet misses changes in position. This experiment uses observed frames and does not test text-only generation.')
fig('Horizon','Figure M5. Forecast quality over ten predicted frames. Both methods receive the same first two frames and no later observations.')
fig('preview','Figure M6. Fifth predicted frame for the first six validation clips. Columns show the reference, repeated input and Motion128 forecast, from left to right.',8.2)
p='../CourseWork/MiniVideoPoet_Motion128.docx';d.save(p);print(len(docx.Document(p).inline_shapes),zipfile.ZipFile(p).testzip())
