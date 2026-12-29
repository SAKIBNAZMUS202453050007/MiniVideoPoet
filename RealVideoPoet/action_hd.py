from pathlib import Path
import numpy as np,cv2 as cv
from PIL import Image
o=Path('ActionHoldout');h=o/'HD'
for folder,file,nums,slug in [('HanfuVerified','Garden0',[0,30,60],'Hanfu'),('Experiments','04_KobePaint',[30],'Paint'),('Kaggle_output','Alpine',[0,30,60],'Alpine')]:
 v=cv.VideoCapture(f'{folder}/{file}.mp4')
 for j in nums:
  v.set(1,j);ok,a=v.read();assert ok and a.shape==(720,1280,3)
  cv.imwrite(str(h/f'{slug}{j}.png'),a)
 v.release()
for name in ['Hanfu','Alpine']:
 a=np.hstack([cv.imread(str(h/f'{name}{i}.png')) for i in (0,30,60)])
 cv.imwrite(str(h/f'{name}Strip.png'),a)
v=cv.VideoCapture('Kaggle_output/KobeWalk.mp4');v.set(1,60);cv.imwrite(str(h/'KobeEnd.png'),v.read()[1]);v.release()
a=np.vstack([cv.imread(str(h/f'{name}Strip.png')) for name in ['Hanfu','Alpine']]+[np.hstack([cv.imread(str(h/f'{n}.png')) for n in ['Kobe','Paint30','KobeEnd']])])
cv.imwrite(str(h/'Overview4K.png'),a)
print(a.shape)

