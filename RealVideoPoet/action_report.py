import docx,io,zipfile,json,numpy as np
from pathlib import Path
from docx.shared import Pt,Cm
from docx.oxml.ns import qn
from PIL import Image
o=Path('ActionHoldout')
d=docx.Document('CourseWork/MiniVideoPoet_Audio_Review.docx')
def at(s):return next(z for z in d.paragraphs if z.text.startswith(s))
def add(t,c=False):
 z=anchor.insert_paragraph_before(t);z.paragraph_format.line_spacing=1.15 if c else 1.5
 for r in z.runs:r.font.name='Times New Roman';r.font.size=Pt(11 if c else 12);r.italic=c
 return z
def fig(f,cap,w=14):
 z=anchor.insert_paragraph_before();z.alignment=1;z.paragraph_format.keep_with_next=True;z.paragraph_format.line_spacing=1
 z.add_run().add_picture(str(o/f),width=Cm(w));add(cap,True)
def replacepic(s,f):
 z=at(s)._p.getprevious()
 assert z.xpath('.//a:blip')
 rel,img=d.part.get_or_add_image(str(o/f))
 z.xpath('.//a:blip')[0].set(qn('r:embed'),rel)
 with Image.open(o/f) as im:
  for node in z.xpath('.//wp:extent|.//a:xfrm/a:ext'):
   node.set('cx',str(Cm(15)));node.set('cy',str(Cm(15*im.height/im.width)))
replacepic('Figure T2.','HD/HanfuStrip.png')
replacepic('Figure T5.','HD/Paint30.png')
anchor=at('B.6.12 ')
fig('HD/AlpineStrip.png','Figure T13. First, middle and last frames of the pretrained Alpine example. Each frame is 1280 × 720. This reference illustrates visual detail and is excluded from the decoder metrics.',15)
anchor=at('B.7 ')
add('B.6.20 Action holdout and new prompt tests').style='Heading 3'
add('Following VideoPoet [1], we distinguish text-only generation from tasks that receive visual context. We separately evaluate exact token prediction, text alignment and motion, motivated by VBench [20]. The experiments below use our own measurements rather than the full VBench protocol.')
add('We selected every sixth action in the stored UCF101 class order, starting with the first. This excluded eye makeup, basketball dunk, bowling, fencing, high jump, kayaking, pizza tossing, salsa spin and tai chi. We excluded all 817 training clips for those actions and trained a new decoder from scratch on 3,988 clips from the remaining 45 classes. Training and validation shared no source groups. The exclusion applies to decoder training. The fixed visual codec and pretrained text encoder may have seen related material.')
fig('01_Exposure.png','Figure H1. Teacher-forced prediction of 256 tokens per clip. The 9.01 percentage-point gap is measured on one class split. Class difficulty may also affect it.')
add('For text-only generation, the decoder received no reference image. We sampled 12 frames per prompt using seeds 17, 28 and 39, a temperature of 0.9 and the 32 most likely tokens. We compared 54 original descriptions with nine additional descriptions of the excluded actions. For example, the kayaking prompt became “A paddler moves through a river.” Both the vocabulary and the held-out action can influence this result.')
fig('02_CLIP.png','Figure H2. CLIP [8] cosine similarity averaged over frames 1, 5, 9 and 12. Each control rotates captions within its group. Error bars show one standard deviation across three sampling seeds.')
add('For held-out actions the mean matched score was 0.22051 versus 0.22053 with rotated captions. New descriptions scored 0.21687 versus 0.21591. The 64 × 64 outputs did not reliably depict the requested actions. The small score differences do not establish semantic control.')
add('B.6.21 Frozen task sequence and controls').style='Heading 3'
add('A separate experiment used the original multitask checkpoint, which had trained on all 54 actions. For each action, we passed the first validation clip’s first visual token grid to the decoder. It generated three further frames, continued to frame 12, then predicted the right halves of the last four frames from their generated left halves. Its weights remained unchanged. This tests a task combination on familiar classes, separate from the nine-class exclusion experiment.')
fig('03_Chain.png','Figure H3. Right-half token agreement with the original video, averaged over 54 clips and three seeds. The final two bars compare the same four frames before and after completion. Earlier bars also differ in prediction horizon.')
add('For the data-size experiment we used nested subsets sampled within each class. Each run used the same random initialization, 2,000 optimizer updates, batch size 12 and a cosine learning-rate schedule. A smaller subset therefore repeated clips more often.')
fig('04_Size.png','Figure H4. Unseen-action accuracy rose from 20.01% to 25.14% across the three training sizes. Each size was trained once.')
fig('05_Ablation.png','Figure H5. At inference, rotating the text embeddings reduced unseen accuracy by only 0.07 percentage points. Removing the embedding entirely had a larger effect. This distinction limits claims about prompt understanding.')
add('B.6.22 Transfer to MSVD and a third motion model').style='Heading 3'
add('We froze the UCF101 decoder and encoded the first four sampled frames of 96 MSVD clips with the same visual codec. We zeroed the text vector on both datasets and evaluated teacher-forced prediction. Exact matches reached 24.66% on MSVD, 20.74% on seen UCF101 actions and 14.98% on held-out UCF101 actions. The datasets differ in sampling and content. A higher score on MSVD cannot demonstrate that the model recognizes an action.')
fig('07_Transfer.png','Figure H6. First-four-frame token accuracy with no text signal. The MSVD evaluation uses 24,576 tokens.')
add('We also compared three separately configured Motion128 forecasters trained on MSVD. V3 initialized its base from the rerun of V1. Spatial weights combined three consecutive changes from four observed frames. Training favored clips with sustained motion. We optimized over three predicted steps for 900 updates, selecting update 500 on 32 tuning clips. V1 and V2 used the last two observations. All models predicted frames 5 through 12 on the other 64 clips. The earlier V1 selection used the full validation pool, so this comparison is exploratory.')
fig('06_Versions.png','Figure H7. Gain over repeating frame 4 across eight forecast steps. A negative difference favors repetition.')
add('In the downloaded V3_Study.zip run, mean PSNR was 22.91 dB for repetition, 22.71 for V1, 22.55 for V2 and 22.40 for V3. Mean absolute frame change was 0.25, 0.69 and 0.78 for the learned models versus 7.44 in the reference. V3 produced more change but still underestimated motion. Another notebook execution displayed update 200 and 22.51 dB for V3. We report the locally archived run throughout to keep graphs and checkpoints paired.')
anchor=at('References')
add('The class holdout provides a direct test of the decoder’s limits. Increasing the training set improved next-token prediction, yet the generated clips scored almost equally well against matched and mismatched prompts. The next useful comparison would test prompt-specific changes in action while holding the scene and sampling seed fixed.')
dest='CourseWork/MiniVideoPoet_ZeroShot_V3.docx';d.save(dest)
v=docx.Document(dest)
imgs=[v.part.related_parts[b.get(qn('r:embed'))].blob for b in v._element.xpath('.//a:blip')]
for b in imgs:Image.open(io.BytesIO(b)).verify()
files=[p for p in o.glob('0*.png') if 'small' not in p.name]
assert len(files)==7 and all(f.read_bytes() in imgs and Image.open(f).size==(3840,2160) for f in files)
print(len(imgs),zipfile.ZipFile(dest).testzip())
with zipfile.ZipFile(o/'Research_Graphs.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in files+[o/'HD/Overview4K.png',o/'V3/comparison4K.png',o/'chain_inputs.csv',o/'split.csv',o/'transfer.csv',o/'stages.npy',o/'test.npz',o/'clip.npy',o/'novel.json',o/'V3/v3_progress.csv']:
  z.write(p,p.name)
print(zipfile.ZipFile(o/'Research_Graphs.zip').testzip())
