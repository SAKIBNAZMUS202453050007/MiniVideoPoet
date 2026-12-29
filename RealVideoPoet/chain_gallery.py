from pathlib import Path
import json,cv2,zipfile
root=Path('Chain')
items=[('AnimateHD','01 / Animate','The renderer estimates the sailboat position from a still of its own scene and animates the ocean for four seconds.'),('StyleHD','02 / Stylize','A fixed palette and ink filter transform those 96 frames.'),('SailChainHD','03 / Continue','Mast tracking and wave matching initialize six additional seconds. The entire clip uses the procedural scene.'),('animation','Model / Image input','VideoPoet-style decoder, walking preset. Native output is 128 pixels square after super-resolution.'),('extended','Model / Continue','Five continuation passes reuse the last two frames of each segment. Subject detail degrades.'),('style','Filter / Recolor','The stylization stage is external to the decoder.'),('chained','Model / Continue after styling','The same checkpoint receives the filtered clip without retraining. Scene identity and style drift.'),('edit','Model / Inpaint','Right half completion from the last four frames of the unstylized extension.')]
page="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>MiniVideoPoet | Motion studies</title><style>body{background:#f8f5ee;color:#202936;margin:5% auto;width:92%;max-width:980px;font:17px/1.55 system-ui}h1,h2{font-family:Georgia}h1{font-size:42px}video,img{width:100%;border-radius:8px;background:#102030}article{margin-bottom:42px}.small{max-width:360px}a{color:#176669}</style><h1>From one frame to ten seconds</h1><p>Two separate experiments explore the same task sequence. The HD scene uses procedural graphics. The smaller videos show the learned decoder's actual output.</p><a href="SailInput.png">Open the starting image</a>"""
for i,(name,title,desc) in enumerate(items):
 p=root/(name+'.mp4');cap=cv2.VideoCapture(str(p));n=0
 while cap.read()[0]:n+=1
 assert n==[96,96,240,12,60,12,60,4][i]
 if i==3:page+='<h1>Single-checkpoint test</h1><a href="input.png">Starting image</a> &nbsp; <a href="run.json">Run settings</a>'
 page+=f'<article><h2>{title}</h2><p>{desc}</p><video class="{"small" if i>=3 else "hd"}" controls preload="metadata" src="{p.name}"></video></article>'
(root/'index.html').write_text(page,encoding='utf8')
with zipfile.ZipFile('Chain_Demos.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in root.iterdir():
  if p.suffix!='.py' and p.is_file():z.write(p,p.name)
with zipfile.ZipFile('Chain_Demos.zip') as z:assert z.testzip() is None
print('Verified',len(items))
