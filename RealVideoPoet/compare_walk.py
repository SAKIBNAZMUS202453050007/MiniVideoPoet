import cv2, numpy as np
from pathlib import Path
base=Path("Kaggle_output")
videos=[cv2.VideoCapture(str(base/("NightWalk_HD"+ext+".mp4"))) for ext in ("","_RealESRGAN_1080p")]
rows=[]
for i in range(49):
    pair=[]
    for v in videos:
        ok,f=v.read()
        assert ok and v.get(5)==24
        pair.append(f)
    assert pair[1].shape==(1080,1920,3)
    if i in (0,24,48):
        a,b=pair
        a=cv2.resize(a,(1920,1080),interpolation=cv2.INTER_CUBIC)
        rows.append(np.hstack([p[150:455,680:1240] for p in [a,b]]))
        if i==24:cv2.imwrite(str(base/'NightWalk_HD_RealESRGAN_1080p.jpg'),b)
for v in videos:
    assert not v.read()[0]
    v.release()
cv2.imwrite(str(base/'NightWalk_compare.jpg'),np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,97])
