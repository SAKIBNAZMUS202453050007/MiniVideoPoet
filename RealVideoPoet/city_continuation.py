"""Temporal forecast on native city clips. Use only observed context for estimation."""
import cv2,numpy as np,json
from predict_motion import forecast,getnet,save
from pathlib import Path
def project(frames,n=5):
    gray=[cv2.cvtColor(x,cv2.COLOR_BGR2GRAY) for x in frames[-4:]]
    history=[]
    for a,b in zip(gray,gray[1:]):
        pts=cv2.goodFeaturesToTrack(a,400,.012,12)
        if pts is None:continue
        q,status,_=cv2.calcOpticalFlowPyrLK(a,b,pts,None)
        ok=status.ravel()==1
        if ok.sum()<10:continue
        m,mask=cv2.estimateAffinePartial2D(pts[ok],q[ok],ransacReprojThreshold=1.8)
        if m is not None and mask.mean()>.45:history.append(m)
    h,w=gray[-1].shape
    a=np.eye(3)
    if history:
        a[:2]=np.median(history,0)
        if abs(np.linalg.det(a)-1)>.04 or np.linalg.norm(a[:2,2])>25:a=np.eye(3)
    return [cv2.warpAffine(frames[-1],np.linalg.matrix_power(a,i)[:2],(w,h),flags=cv2.INTER_LANCZOS4,borderMode=cv2.BORDER_REFLECT) for i in range(1,n+1)]
if __name__=='__main__':
    net=getnet()
    scores={}
    for name,start in [('Kobe',4.5),('NightRoad',6)]:
        v=cv2.VideoCapture('examples/'+name+'.mp4')
        fps=v.get(5);v.set(1,round(fps*start)-14)
        clip=[cv2.resize(v.read()[1],(960,540),interpolation=cv2.INTER_AREA) for _ in range(24)]
        v.release()
        context=clip[:15]
        variants={'static':[context[-1]]*5,'neural':forecast(net,*context[-2:],5),'camera':project(context)}
        scores[name]={}
        for label,frames in variants.items():
            scores[name][label]=[round(cv2.PSNR(f,t),3) for f,t in zip(frames,clip[15:20])]
            if label!='static': save(context+frames,'samples/'+name+'_'+label+'.mp4',fps)
    print(scores)
    Path('city_continuation.json').write_text(json.dumps(scores,indent=2))
