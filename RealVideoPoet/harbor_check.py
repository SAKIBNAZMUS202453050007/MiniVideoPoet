"""Decode every output frame, record dimensions, frame rate and adjacent pixel changes."""
import cv2,numpy as np,json
from pathlib import Path
def summarize(path):
    v=cv2.VideoCapture(str(path));fps=v.get(5)
    prev=None;changes=[];preview=[]
    n=int(v.get(7))
    for i in range(n):
        ok,frame=v.read()
        assert ok
        if i in [0,n//2,n-1]:preview.append(cv2.resize(frame,(300,200),interpolation=cv2.INTER_AREA))
        if i==n//2:cv2.imwrite(str(path.with_suffix('.jpg')),frame)
        if prev is not None:changes.append(cv2.absdiff(prev,frame).mean())
        prev=frame
    assert n>1 and fps>0 and not v.read()[0]
    v.release()
    cv2.imwrite(path.stem+'_review.jpg',np.hstack(preview))
    return dict(frames=n,width=frame.shape[1],height=frame.shape[0],fps=fps,seconds=n/fps,mean_adjacent_difference=float(np.mean(changes)))
if __name__=='__main__':
    summary={p.name:summarize(p) for p in Path('Kaggle_output').glob('Harbor*.mp4')}
    print(summary)
    if summary:Path('harbor_metrics.json').write_text(json.dumps(summary,indent=2))
