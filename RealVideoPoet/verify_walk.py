from pathlib import Path
import cv2,numpy as np,json,sys
src=Path('Kaggle_output/NightWalk_HD.mp4')
v=cv2.VideoCapture(str(src))
fps=v.get(5)
frames=[]
while True:
    ok,f=v.read()
    if not ok:break
    assert f.shape==(720,1280,3)
    frames.append(f)
assert len(frames)==int(v.get(7)) and fps>0
v.release()
diff=[float(cv2.absdiff(a,b).mean()) for a,b in zip(frames,frames[1:])]
assert min(f.std() for f in frames)>5
stats=dict(width=1280,height=720,count=len(frames),fps=fps,duration=len(frames)/fps,adjacent_change=[min(diff),float(np.median(diff)),max(diff)])
print(stats)
src.with_suffix('.json').write_text(json.dumps(stats,indent=2))
cv2.imwrite(str(src.with_suffix('.jpg')),frames[len(frames)//2],[cv2.IMWRITE_JPEG_QUALITY,97])
picks=np.linspace(0,len(frames)-1,12,dtype=int)
thumb=[cv2.resize(frames[i],(320,180),interpolation=cv2.INTER_AREA) for i in picks]
cv2.imwrite('walk_review.jpg',np.vstack([np.hstack(thumb[i:i+3]) for i in range(0,12,3)]))
