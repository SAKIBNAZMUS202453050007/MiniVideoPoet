import cv2 as cv,numpy as np,json,matplotlib.pyplot as plt
from pathlib import Path
o=Path('StyleStudy')
grid=np.stack(np.meshgrid(np.arange(640),np.arange(360)),2).astype('float32')
def warp(x,h):return cv.remap(x,h,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
for name,source,base,n,start in [('Kobe','Kaggle_output/KobeWalk.mp4','Experiments/04_KobePaint.mp4',61,1),('Chain','Experiments/06_Forecast.mp4','Experiments/07_ForecastPaint.mp4',48,36)]:
 vs=[cv.VideoCapture(str(f)) for f in (source,base,o/(name+'.mp4'))]
 assert all(v.get(5)==12 for v in vs)
 rows=[]
 for i in range(n):
  frames=[v.read()[1] for v in vs]
  assert all(f.shape==(720,1280,3) for f in frames)
  a,b,c=[cv.resize(f,(640,360),interpolation=cv.INTER_AREA) for f in frames]
  if i>=start:
   h=grid+cv.calcOpticalFlowFarneback(cv.cvtColor(a,6),cv.cvtColor(ap,6),None,.5,4,19,4,7,1.5,0)
   mask=cv.absdiff(a,warp(ap,h)).mean(2)<12
   rows.append([i,*[float(cv.absdiff(x,warp(y,h))[mask].mean()) for x,y in [(b,bp),(c,cp)]],*[float(cv.absdiff(a,x).mean()) for x in [b,c]],float(mask.mean())])
  ap,bp,cp=a,b,c
 assert not any(v.grab() for v in vs)
 for v in vs:v.release()
 (o/(name+'Decoded.json')).write_text(json.dumps(rows))
 x,b,c,*_=np.array(rows).T
 print(name,np.mean(rows,0),100*(1-c.mean()/b.mean()))
 fig,ax=plt.subplots(figsize=(7,3))
 for val,label,color in [(b,'Independent frames','#b75c33'),(c,'Motion compensation','#205c75')]:
  ax.plot(x-start+1,val,label=label,color=color,linewidth=1.6)
 ax.set(xlabel='Predicted frame' if start>1 else 'Frame transition',ylabel='Mean absolute BGR error',ylim=(0,max(b.max(),c.max())*1.35))
 ax.grid(axis='y',alpha=.22);ax.legend(frameon=False,ncol=2,loc='upper center');ax.spines[['right','top']].set_visible(False);fig.tight_layout();fig.savefig(o/(name+'.png'),dpi=200);plt.close()
cv.imwrite(str(o/'review.jpg'),np.hstack([cv.resize(cv.imread(str(o/(k+'.jpg'))),(320,540)) for k in ('Kobe','Chain')]))
