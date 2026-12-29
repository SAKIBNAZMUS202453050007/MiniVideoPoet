from pathlib import Path
import json,cv2,base64,re
root=Path('../Kaggle_output')
v=cv2.VideoCapture(str(root/'Alpine_Watercolor.mp4'))
frames=[v.read()[1] for i in range(61)]
assert all(x is not None for x in frames)
cv2.imwrite('Alpine_end.png',frames[-1])
n=json.load(open('../Alpine.ipynb'))
a,b,c=n['cells']
a['source']=['# Alpine | Continue a watercolor shot\nThe input is the last painted frame of the earlier Wan horse clip. Generate 60 additional frames with the same Wan 2.2 TI2V 5B weights, skipping the overlap. Join locally to the first 60 frames.']
s=''.join(b['source']);print(s[:90])
i=s.index('"""')+3
b['source']=(s[:i]+base64.b64encode(cv2.imencode('.jpg',frames[-1],[cv2.IMWRITE_JPEG_QUALITY,97])[1].tobytes()).decode()+s[s.index('"""',i):]).splitlines(True)
s=''.join(c['source']).replace('Alpine.mp4','AlpineNext.mp4').replace('for f in frames:', 'for f in frames[1:]:').replace("prompt='A single","prompt='Watercolor painting on textured paper with fine ink contours. Keep the same painted colors, flowing brushstrokes and soft outlines throughout. A single")
s=re.sub(r'manual_seed\(\d+\)','manual_seed(921)',s)
s=s.replace('realistic wildlife film','hand-painted watercolor animation').replace("ref=ImageOps.pad(Image.open('Alpine.jpg').convert('RGB'),(1280,736),color=(22,22,22))","ref=ImageOps.pad(Image.open('Alpine.jpg').convert('RGB'),(1280,736),color=(22,22,22))")
print([l for l in s.splitlines() if 'prompt=' in l or 'frames[1' in l or 'negative=' in l])
c['source']=s.splitlines(True)
for cell in (b,c):
 cell.update(outputs=[],execution_count=None)
 compile(''.join(cell['source']),'cell','exec')
compile(s.split('"""')[1],'worker','exec')
json.dump(n,open('AlpineNext.ipynb','w'))


