import docx,zipfile,io
from pathlib import Path
from docx.shared import Cm,Pt
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from PIL import Image
d=docx.Document('CourseWork/MiniVideoPoet_Audited_Full.docx')
p=d.paragraphs
o=Path('AudioAudit')
def fmt(z,sz=12):
 for r in z.runs:r.font.name='Times New Roman';r.font.size=Pt(sz)
def settext(i,s):
 p[i].text=s;fmt(p[i])
settext(189,'The four decoders were evaluated on the same UCF101 validation clips. Figures 22–25 show the six most frequent visual tokens. Rows identify true tokens and columns identify predictions. Each cell reports a rounded percentage of its row. Rest groups the other 506 tokens, so its diagonal cell includes errors. The accuracy below each panel uses all 512 token identities.')
settext(245,'Of 487,936 predictions, the GRU matched 54,172 tokens and the LSTM matched 49,866. Figures R11 and R12 use the same six tokens and row percentages as Figures 22–25. The full matrices determine exact accuracy.')
def matrix(i,items):
 t=d.add_table(rows=len(items)//2,cols=2);t.autofit=False;t.alignment=1
 for c in t.columns:c.width=Cm(7.5)
 for j,(name,title) in enumerate(items):
  c=t.cell(j//2,j%2);c.width=Cm(7.5)
  z=c.paragraphs[0];z.alignment=1;z.paragraph_format.line_spacing=1;z.paragraph_format.space_after=Pt(1);z.paragraph_format.keep_with_next=True
  z.add_run().add_picture(str(o/(name+'.png')),width=Cm(6.8))
  z=c.add_paragraph(title);z.alignment=1;fmt(z,10);z.paragraph_format.line_spacing=1;z.paragraph_format.space_after=Pt(6);z.paragraph_format.keep_with_next=j<len(items)-1
 for row in t.rows:row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
 p[i]._p.addprevious(t._tbl)
 for z in p[i:i+len(items)*2]:z._p.getparent().remove(z._p)
matrix(203,[('gpt','Figure 22. GPT-style (12.00%)'),('llama','Figure 23. Llama-style (35.63%)'),('multimodal','Figure 24. Multimodal (32.98%)'),('videopoet','Figure 25. VideoPoet-style (29.39%)')])
matrix(246,[('gru','Figure R11. GRU (11.10%)'),('lstm','Figure R12. LSTM (10.22%)')])
a=p[353]
def add(s,cap=False):
 z=a.insert_paragraph_before(s);fmt(z,11 if cap else 12);z.paragraph_format.line_spacing=1.15 if cap else 1.5
 if cap:z.runs[0].italic=True
 return z
def fig(n,s):
 z=a.insert_paragraph_before();z.alignment=1;z.paragraph_format.line_spacing=1;z.paragraph_format.keep_with_next=True
 z.add_run().add_picture(str(o/n),width=Cm(14))
 add(s,True)
add('B.6.8.1 Recovering simultaneous notes from silent video').style='Heading 4'
add('We generated ten silent keyboard clips with 14 events each. Each event lasted 4 to 18 frames and contained a rest or up to three notes. At 24 frames per second, each frame corresponded to 1,000 audio samples at 24 kHz. A color threshold in eight fixed key regions identified active pitches. A synthesizer then combined decaying harmonics and slightly detuned tones for the observed keys.')
add('The visual detector recovered all 1,526 displayed pitch sets. We independently estimated active frequencies from the synthesized waveform and required an exact match with the source pitch set. The detector matched 1,428 frames (93.6%) both before and after AAC encoding. The same 98 frames failed in both checks, so the discrepancy was already present before compression.')
fig('Chords_Blue.png','Figure V1. Exact matches by number of active keys. Counts were 426/426 for rests, 377/386 for single notes, 269/285 for pairs and 356/429 for three-note chords.')
add('Three-note chords accounted for 73 of the 98 mismatches. In trial 3, the detector disagreed with the displayed keys in 38 of 176 frames. The highlighted intervals below show where to inspect the synthesized sound. This test measures agreement with a pitch detector on a controlled display. It cannot establish whether an instrument sounds natural or whether individual fingers strike the correct strings.')
fig('Sound.png','Figure V2. Trial 3 after AAC encoding. Shaded waveform intervals mark pitch-set mismatches. The spectrogram below shows the frequencies present over time.')
dest='CourseWork/MiniVideoPoet_Audio_Review.docx';d.save(dest)
v=docx.Document(dest);blobs=[v.part.related_parts[x.get(qn('r:embed'))].blob for x in v._element.xpath('.//a:blip')]
for b in blobs:Image.open(io.BytesIO(b)).verify()
assert all((o/(n+'.png')).read_bytes() in blobs for n in ['Chords_Blue','Sound','gpt','llama','multimodal','videopoet','gru','lstm'])
print(len(blobs),zipfile.ZipFile(dest).testzip())
