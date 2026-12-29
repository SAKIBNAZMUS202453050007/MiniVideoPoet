from pathlib import Path as P
import cv2,sys,subprocess,numpy as np,html,re,zipfile,pymupdf,xml.etree.ElementTree as E
sys.path.insert(0,'vendor')
import imageio_ffmpeg as ff
z=zipfile.ZipFile('Research_Report.docx')
xml=E.fromstring(z.read('word/document.xml'))
word=' '.join(xml.itertext())
pdf=pymupdf.open('Research_Report.pdf')
text=' '.join(p.get_text() for p in pdf)
for term in ['Trio','guitar','violin','piano','Hanfu','SSIM','inference time','confusion matrix','audio-to-video','audio-video continuation','Real-ESRGAN','Harbor','LTX-Video','CogVideoX','T5-small','Gradio']:
 print(term,word.lower().count(term.lower()),text.lower().count(term.lower()))
pages=[P(i) for i in ['Experiments.html','Gallery.html','Sharp/index.html','Chain/index.html','studio.html']]
refs={}
for page in pages:
 for link in re.findall(r'(?:href|src)=["\x27]([^"\x27]+)["\x27]',page.read_text(encoding='utf8')):
    if ':' not in link and not link.startswith('#'):
        p=(page.parent/link).resolve()
        refs.setdefault(p,[]).append(page.as_posix())
        if not p.exists():print('broken',page,link)
doc=['''<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>MiniVideoPoet | Evidence check</title><style>body{max-width:1060px;margin:4vw auto;padding:16px;font:16px/1.5 system-ui;color:#153044}h2{margin-top:36px}a{color:#08655b}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:9px;border-bottom:1px solid #cedbdd}th{background:#edf6f5}section{overflow:auto}small{color:#49647a}</style><h1>MiniVideoPoet · Evidence check</h1><p>Snapshot of the 12-page draft. Click a file to inspect it. A gallery link does not mean a result appears in the draft. Audio durations measure decoded samples, not musical alignment.</p>
<p><a href="Research_Report.pdf">Original PDF</a> · <a href="Research_Report.docx">Word draft</a> · <a href="Model_Graphs/scores.csv">Measurements</a></p>
<h2>Missing from the draft</h2><p>All Trio, Duet and Piano tests below. Page 8 describes a separate horse sound experiment. The rhythm edits reuse existing footage. MusicDriven retimes motion, MotionScore triggers samples from motion, and Continuation uses a rule-based variation over existing frames. The chamber edits combine two takes.</p>
<p>All six revised graphs and four token matrices. Earlier results appear on pages 1, 3–5 and 9. The validation comparison is at step 1,500. The matrix images group 500 tokens into Other. The CSV files retain all 512 classes.</p>
<p>Separate trained-model task examples and Sharp comparisons need their own attribution. The Sharp tests use one development scene. The existing Alpine demonstration on pages 7–8 is separate from the deferred AlpineNext run. Hanfu verified from HanfuOutputs.zip. Wan garden walk and watercolor edit, 10 seconds each at 720p and 12 fps. Separate optical flow repair test on alternating masked frames improved mean masked PSNR over adjacent frame averaging from 22.03 to 25.66 dB for Hanfu and 32.17 to 36.75 dB for Alpine.<br><a href="HanfuVerified/Garden0.mp4">Garden0.mp4</a> | <a href="HanfuVerified/Garden1.mp4">Garden1.mp4</a> | <a href="HanfuVerified/Garden10.mp4">Garden10.mp4</a> | <a href="HanfuVerified/Garden_Watercolor.mp4">Garden_Watercolor.mp4</a> | <a href="HanfuVerified/HanfuMasked.mp4">HanfuMasked.mp4</a> | <a href="HanfuVerified/HanfuRepaired.mp4">HanfuRepaired.mp4</a> | <a href="HanfuVerified/HanfuRepair.png">HanfuRepair.png</a> | <a href="HanfuVerified/HanfuRepair.json">HanfuRepair.json</a> | <a href="HanfuVerified/AlpineRepair.png">AlpineRepair.png</a> | <a href="HanfuVerified/AlpineRepaired.mp4">AlpineRepaired.mp4</a> | <a href="HanfuVerified/AlpineRepair.json">AlpineRepair.json</a> | <a href="repair_flow.py">repair_flow.py</a></p>''']
def table(title,rows,cols):
 doc.append('<h2>'+title+'</h2><section><table><tr>'+''.join('<th>'+x+'</th>' for x in cols)+'</tr>')
 for row in rows:doc.append('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>')
 doc.append('</table></section>')
def link(p):return f'<a href="{p.as_posix()}">{html.escape(p.name)}</a>'
def galleries(p):return ', '.join(sorted(set(refs.get(p.resolve(),[])))) or '—'
for folder in ['TrioLab','Duet','Piano','Sharp','Chain','Kaggle_output','samples']:
 rows=[]
 for p in sorted(P(folder).glob('*.mp4')):
    if folder=='samples' and p.stem not in ['image','continue','inpaint','motion']:continue
    v=cv2.VideoCapture(str(p))
    fps=v.get(5);n=0
    while v.grab():n+=1
    size=f'{int(v.get(3))}×{int(v.get(4))}'
    v.release()
    a=subprocess.run([ff.get_ffmpeg_exe(),'-v','error','-i',str(p),'-map','0:a:0','-ac','1','-ar','16000','-f','f32le','-'],capture_output=True)
    x=np.frombuffer(a.stdout,'<f4')
    audio='none' if not len(x) else (f'{len(x)/16000:.3f}' if x.std()>.0001 else 'silent')
    row=[link(p),size,n,round(n/fps,3) if fps else 'error',audio,galleries(p)]
    rows.append(row)
    if folder=='TrioLab' or n==0:print(p.name,*row[1:])
 table(folder,rows,['File','Pixels','Frames','Video (s)','Audio (s)','Linked from'])
for folder in ['Separate_Graphs','Confusion_Matrices']:
 rows=[]
 for p in sorted(P(folder).glob('*.png')):
    assert cv2.imread(str(p)) is not None
    data=P('Model_Graphs/scores.csv') if folder=='Separate_Graphs' else p.with_name(p.stem+'_512.csv')
    rows.append([link(p),link(data),galleries(p)])
 table(folder,rows,['Figure','Measurement file','Linked from'])
P('EvidenceCheck.html').write_text(''.join(doc)+'</html>',encoding='utf8')

file=P('EvidenceCheck.html')
file.write_text(file.read_text(encoding='utf8').replace('<h2>Missing','<h2>Verified archives and source files</h2><p><a href="Separate_Graphs.zip">Six revised graphs</a> · <a href="Confusion_Matrices.zip">Four matrices, CSV and code</a> · <a href="Music_Demos.zip">Recorded-note demos and code</a></p>\n<p>The music archive has four video visualizations and 20 note samples. Its highlighted notes and rule-based continuation are separate from the HD Trio clips. See <a href="Duet/README.txt">method and attribution</a>, <a href="duet.py">duet.py</a> and the separately stored <a href="Music_Demo.ipynb">music notebook</a>.</p>\n<p>HD Trio sources · <a href="Studio_Trio.ipynb">Wan notebook</a> · <a href="TrioLab/rhythm.py">Rhythm edits</a> · <a href="trio_session.py">Audio timing and continuation</a> · <a href="score_trio.py">Motion score</a> · <a href="smooth_trio.py">Smooth edit</a></p>'+'<h2>Missing'),encoding='utf8')
