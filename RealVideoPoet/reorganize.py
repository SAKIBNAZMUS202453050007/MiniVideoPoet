from docx import Document
from docx.shared import Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH as A
from docx.oxml.ns import qn
import re,zipfile
d=Document('CourseWork/MiniVideoPoet_ZeroShot_V3.docx')
P=d.paragraphs
b=d._element.body
g={};i=-1
for e in list(b)[:-1]:
 if e.tag==qn('w:p'):i+=1;g[i]=[]
 g[i].append(e);b.remove(e)
used=set()
def put(a,z=None):
 for j in range(a,(z or a)+1):
  assert j not in used,j
  used.add(j)
  for e in g[j]:b.insert(-1,e)
def h(t,l=1):
 p=d.add_heading(t,l)
 if l==1 and not t.startswith(('1. ','2. ')):p.paragraph_format.page_break_before=True
def txt(t):d.add_paragraph(t)
P[8].text=P[8].text.replace(' (Part A)','').replace(' (Part B)','')
for i in range(22,26):P[i].text=re.sub(r' \((Tables 1|B.3|Section B|Table 12).*','.',P[i].text)
put(0,2);h('1. Abstract');put(4,5);h('2. Introduction');put(7,10)
h('3. Research problem and motivation');put(12,13);h('3.1 Research questions',2);put(27,31)
h('4. Research objectives and contributions');put(15,25)
h('5. Background and related work');put(33,37)
h('6. Datasets and preprocessing');h('6.1 UCF101 and pedestrian footage',2);put(83,85);h('6.2 Paired video, audio and captions',2);put(240,244)
h('7. Mathematical formulation');put(39,75)
h('8. Model architectures');h('8.1 Visual tokens and text conditioning',2);put(87);put(80);h('8.2 Four Transformer decoders',2);put(95,96);h('8.3 Recurrent baselines',2);put(208);h('8.4 Multimodal MiniVideoPoet',2);put(246,249);h('8.5 Conditioning modes',2);put(268,279)
h('9. Experimental methodology and training');h('9.1 Shared training protocol',2);put(89,90);put(204);put(97,98)
h('9.2 Multimodal training over 20 epochs',2);put(261,266)
h('9.3 Attribution of pretrained results',2);put(111,112)
h('10. Experimental results and evaluation')
txt('The first ten experiments examine what each input allows the system to generate or edit. The decoder comparison then tests whether accurate token prediction translates into motion and prompt alignment.')
h('10.1 Text-to-video generation',2);put(156,177);put(294,300);h('Pretrained checkpoints and memory limits',3);put(285,292)
h('10.2 Image-to-video generation',2);put(302,304);put(121,126);put(129)
h('10.3 Video-to-video editing',2);put(316,325);put(331,332)
h('10.4 Video continuation',2);put(306,314);h('Predicting the next five frames of the Alpine clip',3);put(131);put(137,139)
h('10.5 Video inpainting',2);put(327,330);h('Repairing isolated gaps in the Alpine clip',3);put(133,135)
h('10.6 Video stylization',2);txt('The Alpine experiment converts the horse sequence into a painted scene. The main challenge is keeping the contours stable as the horse moves.');put(127,128)
h('10.7 Audio-to-video generation',2);put(334,337)
h('10.8 Video-to-audio generation',2);put(339,348);h('Motion-triggered sound in the Alpine clip',3);put(141,143)
h('10.9 Audio and video continuation',2);put(350,359)
h('10.10 Music performance',2);put(361,380)
h('10.11 Model performance comparison',2)
P[77].text='Does a decoder that predicts more tokens correctly also generate more motion? We compared four Transformer decoders trained on the same 4,844 clips. The real clips changed by 15.56 intensity levels per frame on average.'
put(77,79)
txt('The Llama-style decoder led on token accuracy (35.63%) but produced the least frame change (3.67). GPT-style produced the most change (9.27). Neither value establishes realistic motion because flicker also changes pixel intensities.')
put(91,93);put(99,104);put(106,109);put(144,150);h('Adding GRU and LSTM baselines',3);put(205,207);put(209,231)
h('Reconstruction and multimodal outputs',3);put(251,260);put(280,283)
h('10.12 Summary of findings',2);put(115,116);put(153)
h('11. Zero-shot generalization and task chaining');txt('We distinguish three tests. Holding out actions tests transfer to new classes. Rewording prompts tests sensitivity to language. Reusing a frozen decoder tests whether it can combine operations without a parameter update.')
put(456,464);put(381,407);put(465,473);put(408,425);put(426,450);put(474,481)
h('12. Error analysis');h('12.1 Loss of spatial detail',2);txt('The kayaking examples show how a decoder can preserve broad regions of colour while losing the paddler and boat. Comparing frames from the same time indices makes this failure visible across recurrent architectures.');put(232,237);put(451,455)
h('13. Discussion');put(483,485);h('What did the holdout experiment establish?',2);txt('For excluded actions, matched captions scored 0.22051 and rotated captions scored 0.22053. Rewording gave a small positive difference of 0.00096. These comparisons provide little evidence that the decoder represented the requested action. A pipeline can complete a sequence of operations while failing this semantic test.')
h('14. Limitations and future improvements');put(117,118);put(151,152);put(487,491)
h('15. Conclusion');put(495,496);h('16. References');put(498,518)
h('Appendix A. Comparison graphs and confusion matrices');put(189,202)
h('Appendix B. Reproducibility and model loading');put(119,120);put(154,155);put(178,187);put(493)
print('skipped',[(j,P[j].text[:15]) for j in sorted(set(g)-used)])
import csv,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as m
from docx.shared import Cm
data=list(csv.DictReader(open('SixModels/comparison.csv')))[:4]
fig,ax=m.subplots(1,2,figsize=(6.25,2.7))
fig.subplots_adjust(left=.214,right=.99,top=.83,bottom=.14,wspace=.14)
for j,(a,key,title,limit,ticks) in enumerate(zip(ax,['accuracy','motion'],['Token accuracy (%)','Mean pixel change'],[46,17],[[0,10,20,30,40],[0,4,8,12,16]])):
 v=[float(r[key]) for r in data]
 a.barh(range(4),v,height=.45,color='#2869a1')
 a.set(ylim=(3.55,-.75),xlim=(0,limit),xticks=ticks)
 a.set_yticks(range(4),[r['model'] for r in data] if not j else ['']*4)
 a.set_title(title,fontsize=11,fontweight='bold',pad=10)
 a.spines[:].set_visible(False);a.tick_params(length=0,labelsize=9.6,pad=5)
 a.set_axisbelow(True);a.grid(axis='x',color='#e2e6ea')
 for k,n in enumerate(v):a.text(n+limit*.022,k,f'{n:.2f}',va='center',fontsize=9)
 if j:
  a.axvline(15.56,color='#555555',ls='--',lw=1)
  a.text(15,-.5,'Real clips 15.56',ha='right',fontsize=8.6)
fig.savefig('CourseWork/DecoderComparison.png',dpi=450)
fig.savefig('CourseWork/ComparisonPreview.png',dpi=110)
P[78].clear().add_run().add_picture('CourseWork/DecoderComparison.png',width=Cm(15.5))
P[78].alignment=A.CENTER
P[79].text='Figure 2. Token accuracy on 1,906 held-out UCF101 clips and mean absolute pixel change across 54 generated clips per decoder. Each decoder was trained once.'
P[91].text='Teacher-forced token prediction';P[91].style='Heading 3'
P[261].text='Training losses by stage';P[261].style='Heading 3'
P[8].text=P[8].text.replace('isolating the effect of architecture choices on','examining')
P[188].text=''
P[189].text='Figure numbers retain the identifiers used in the experiment records. '+P[189].text
n=0
for p in d.paragraphs:
 t=p.text
 if not t or p._p.xpath('.//w:drawing'):continue
 if p.style.name.startswith('Heading'):
  if re.match(r'^[AB]\.\d',t):
   prefix=''
   if t.startswith('B.6.') and int(t.split('.')[2].split()[0])>=11:
    n+=1;prefix=('12.2 ' if n==12 else f'11.{n} ');p.style='Heading 2'
   else:p.style='Heading 3'
   p.text=prefix+re.sub(r'^[AB](?:\.\d+)+ ','',t)
  if t.startswith('1.5.'):p.text='7.'+t[4:];p.style='Heading 2'
  level=int(p.style.name[-1])
  p.paragraph_format.keep_with_next=True
  p.paragraph_format.space_before=Pt(12);p.paragraph_format.space_after=Pt(6)
  p.alignment=A.LEFT
  for r in p.runs:
   r.font.name='Times New Roman';r.font.size=Pt({1:17,2:14}.get(level,12));r.bold=True;r.font.color.rgb=RGBColor(0,0,0)
 elif p.style.name=='Normal' and not p._p.xpath('.//m:oMath'):
  cap=t.startswith(('Figure ','Table '))
  if p._p is not P[0]._p and p._p is not P[1]._p and p._p is not P[2]._p and p.alignment!=A.CENTER:
   p.alignment=A.LEFT
   p.paragraph_format.line_spacing=1.15 if cap else 1.5
   p.paragraph_format.space_after=Pt(7)
   for r in p.runs:
    if 'Cambria Math' in str(r.font.name):continue
    r.font.name='Times New Roman';r.font.size=Pt(10.5 if cap else 12)
    if cap:r.italic=False
 for r in p.runs:
  if 'Part B' in r.text or 'Part A' in r.text:r.text=r.text.replace('Part B','Track B').replace('Part A','Track A')
s=d.sections[0];s.different_first_page_header_footer=True
r=s.header.paragraphs[0].add_run('MiniVideoPoet   |   Computer Vision and Pattern Recognition')
r.font.name='Times New Roman';r.font.size=Pt(9);r.font.color.rgb=RGBColor(80,80,80)
out='CourseWork/MiniVideoPoet_Research_Report.docx'
d.save(out)
q=Document(out);print(len(q.inline_shapes),len(q.tables),zipfile.ZipFile(out).testzip(),n)
print([p.text for p in q.paragraphs if p.style.name=='Heading 1'])
