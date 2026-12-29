import docx,json,numpy as np,matplotlib.pyplot as plt,zipfile
from docx.shared import Pt,Cm
from pathlib import Path
def read(p):return json.loads(Path(p).read_text())
m=read('MotionStudy/frames.json')
for index,label in enumerate(['PSNR (dB)','SSIM']):
 fig,ax=plt.subplots(figsize=(7,3))
 for name,c in zip(['freeze','adapter','hybrid'],['#767676','#155274','#b45125']):
  ax.plot(range(1,13),np.mean([np.array(v[name])[:,index] for v in m.values()],0),label=name.capitalize(),marker='o',ms=4,color=c)
 ax.set(xlabel='Predicted frame',ylabel=label,xticks=range(1,13));ax.legend(frameon=False,ncol=3);ax.grid(axis='y',alpha=.2);ax.spines[['right','top']].set_visible(False);fig.tight_layout();fig.savefig('MotionStudy/'+label.split()[0]+'.png',dpi=230);plt.close()
d=docx.Document('CourseWork/MiniVideoPoet_Integrated.docx')
def anchor(n):return next(z for z in d.paragraphs if z.text.startswith(n))
def text(t,cap=False):
 z=a.insert_paragraph_before(t);z.paragraph_format.line_spacing=1.15 if cap else 1.5
 for r in z.runs:r.font.name='Times New Roman';r.font.size=Pt(11 if cap else 12);r.italic=cap
def pic(path,caption,width=15):
 z=a.insert_paragraph_before();z.alignment=1;z.paragraph_format.keep_with_next=True;z.add_run().add_picture(path,width=Cm(width));text(caption,True)
a=anchor('B.4 ')
text('A separate reconstruction study used the 64-pixel visual tokenizer from Part A. We fine-tuned its decoder for 200 updates on 290 frames and their horizontal reflections. Validation error on 41 Dragon Dance frames was lowest before fine-tuning. We therefore retained the original weights.')
text('We then encoded 45 overlapping patches per Kobe frame and blended decoded patches with tapered weights. For 60 frames at 384 × 216, mean RGB PSNR rose from 23.16 to 26.40 dB and SSIM from 0.742 to 0.845 relative to resizing the original super-resolution output. This comparison measures a change in processing and token budget. The patch method uses 2,880 tokens instead of 64 and requires the source frame. It cannot restore details absent from a generated sequence.')
pic('DecoderStudy/wide.png','Figure D1. Kobe reconstruction at three instants. Left to right, reference, original pipeline and overlapping patches. The building outline improves while pedestrians remain indistinct.')
a=anchor('B.6.4 ')
text('We supplied 12 observed Kobe frames at five-frame intervals and predicted the following 12. The hybrid estimates dense motion over five time intervals and blends it with the learned adapter. On the window starting at source frame 224, the adapter achieved 25.51 dB and 0.815 SSIM versus 24.55 dB and 0.792 for the hybrid. We retained the adapter. The plots include two additional starts at frames 160 and 265. These windows overlap and do not represent independent clips.')
for i,n in enumerate(['PSNR','SSIM']):pic('MotionStudy/'+n+'.png',f'Figure M{i+1}. Mean {n} by forecast horizon across three Kobe windows. Freeze repeats the last observation.')
a=anchor('B.6.10 ')
text('The extended keyboard experiment allows rests and up to three simultaneous notes of varying duration. We estimate eight pitch amplitudes from each 1,000-sample window at 24 kHz. The keyboard renders the detected notes at 24 fps. For the reverse direction, key color determines the active pitches and a detuned oscillator bank synthesizes the sound. Reducing detuning from 0.2% to 0.07% reduced cancellation during sustained notes.')
pic('MusicStudy/preview.jpg','Figure K1. A three-note chord in the controlled keyboard display. Bars show upcoming notes from the analyzed sequence.',11)
text('After AAC encoding, detected and displayed pitch sets agreed on 138 of 138 frames in each direction. For continuation, the Bach-trained GRU received six highest-note events from the opening 2.875 seconds and sampled 12 further pitches. Durations followed a fixed pattern. All 183 audiovisual frames agreed. This tests synchronization within a shared representation, not musical quality or natural hand motion.')
text('On ten additional randomized synthetic sequences, the detector matched all active keys in 1,532 of 1,545 frames (99.2%) for the simple tone and 1,466 (94.9%) for the richer timbre before encoding. Adjacent frames share notes, and the test uses the same eight pitches as the demo. These rates do not establish performance on live recordings.')
p='CourseWork/MiniVideoPoet_Updated_Experiments.docx';d.save(p);print(len(docx.Document(p).inline_shapes),zipfile.ZipFile(p).testzip())
