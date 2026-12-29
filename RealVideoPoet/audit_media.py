import cv2 as c, json, zipfile, numpy as np, csv, re
from pathlib import Path as P
from xml.etree import ElementTree as ET
doc=zipfile.ZipFile('Research_Report.docx')
media=[doc.read(x) for x in doc.namelist() if x.startswith('word/media/')]
print('embedded',len(media))
s=' '.join(ET.fromstring(doc.read('word/document.xml')).itertext())
print([s[i-35:i+65] for i in [s.lower().find('audio'),s.lower().find('t5')]])
for folder in ['Separate_Graphs','Confusion_Matrices']:
 figs=list(P(folder).glob('*.png'))
 print(folder,len(figs),sum(p.read_bytes() in media for p in figs))
 assert all(c.imread(str(p)) is not None for p in figs)
for f in ['Separate_Graphs.zip','Confusion_Matrices.zip','Music_Demos.zip']:
 with zipfile.ZipFile(f) as z:assert z.testzip()==None
results=[]
for d in ['TrioLab','HanfuVerified','Chain','Sharp','Kaggle_output','Piano','Violin','Duet','examples','samples']:
 for p in P(d).glob('*.mp4'):
  cap=c.VideoCapture(str(p));n=0
  while cap.grab():n+=1
  results.append([p.as_posix(),n,int(cap.get(7)),cap.get(5),int(cap.get(3)),int(cap.get(4))]);cap.release()
print('videos',len(results),'bad',[r for r in results if not r[1] or r[1]!=r[2]])
with open('MediaCheck.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['path','frames_read','frames_declared','fps','width','height']);w.writerows(results)
