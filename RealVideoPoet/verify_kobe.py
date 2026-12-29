from pathlib import Path
import cv2,numpy as np
src=Path('Kaggle_output/KobeWalk.mp4')
cap=cv2.VideoCapture(str(src))
assert cap.get(5)==12
pairs=[]
for i in range(61):
    ok,f=cap.read()
    assert ok and f.shape==(720,1280,3)
    if i in (0,15,30,45,60):
        pairs.append(np.hstack([f[10:260,200:530],f[10:260,680:1010]]))
    if i==30:cv2.imwrite(str(src.with_suffix('.jpg')),f)
assert not cap.read()[0]
cv2.imwrite('kobe_review.jpg',np.vstack(pairs))
