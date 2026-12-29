import docx,zipfile
from pathlib import Path
from docx.shared import Pt,Cm
o=Path('WalkReview')
d=docx.Document('CourseWork/MiniVideoPoet_Direct_Study.docx')
def at(t):return next(z for z in d.paragraphs if z.text.startswith(t))
def add(t,cap=False):
 z=a.insert_paragraph_before(t);z.paragraph_format.line_spacing=1.15 if cap else 1.5
 for r in z.runs:r.font.name='Times New Roman';r.font.size=Pt(11 if cap else 12);r.italic=cap
 return z
def graph(i,caption):
 z=a.insert_paragraph_before();z.alignment=1;z.paragraph_format.keep_with_next=True
 z.add_run().add_picture(str(next(o.glob(f'0{i}_*[!w].png'))),width=Cm(15))
 add(caption,True)
a=at('B.6.15 ')
graph(1,'Figure Z3a. Mean accuracy across the same 486 hidden frames. Direct prediction exceeds nearest copying by 0.18 percentage points.')
a=at('B.7 ')
add('B.6.16 Quality after video export').style='Heading 3'
add('We decoded the saved 720p files and rescored the 45 hidden frames. The full-resolution variant weights aligned pixels by forward–backward agreement and brightness error. The multi-scale variant averages displacement estimates from full, half and quarter resolution with weights of 0.25, 0.45 and 0.30. Both variants use the same 16 source frames as the previous flow method.')
graph(2,'Figure Z5. Mean color PSNR after encoding. Multi-scale flow reached 21.810 dB versus 21.803 dB for previous flow, a negligible difference.')
graph(3,'Figure Z6. Mean grayscale SSIM at 640 × 360. Previous flow retained the highest mean score.')
add('Multi-scale flow improved SSIM on only 15 of 45 frames. The largest remaining errors occur near the middle of the shot. A separate 24 fps viewing copy retains all 61 source frames and inserts 60 intermediate frames. It has no hidden-frame reference and is excluded from the comparison.')
graph(4,'Figure Z7. Frame-level SSIM for previous and multi-scale flow. The lowest multi-scale score occurs at zero-based frame 30.')
p='CourseWork/MiniVideoPoet_Graphs_Review.docx';d.save(p)
print(len(docx.Document(p).inline_shapes),zipfile.ZipFile(p).testzip())
with zipfile.ZipFile(o/'Graphs.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in [*o.glob('0*_*.png'),o/'measurements.csv']:
  if '_view' not in f.name:z.write(f,f.name)
