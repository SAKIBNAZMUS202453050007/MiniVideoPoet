from sharp_test import *
out=Path('MotionStudy');out.mkdir(exist_ok=True)
def forecast(context):
 d=predict(context)
 depth=np.clip((grid[:,:,1]-245)/187,0,1)
 b=context[-1]
 def track(a):
  pts=cv.goodFeaturesToTrack(cv.cvtColor(a,6),750,.01,8)
  end,status,_=cv.calcOpticalFlowPyrLK(a,b,pts,None)
  good=status.ravel()==1
  return pts[good],end[good]
 A,_=cv.estimateAffinePartial2D(*track(context[0]),ransacReprojThreshold=2)
 cam=(grid@A[:,:2].T+A[:,2]-grid)/11
 d=cam+np.clip(d-cam,-1,1)*(.08+.65*depth[:,:,None])
 d=(d-np.median(d,axis=(0,1))).astype(np.float32)
 p,e=track(context[-2]);last=np.median(e-p,axis=0).reshape(2)
 old=[project(b,d*i+last*sum(.947**k for k in range(i)),1) for i in range(1,13)]
 # Estimate backward motion from several observed time intervals.
 dis=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
 def gray(f):return cv.cvtColor(f,6)
 velocities=[-dis.calc(gray(b),gray(context[-1-j]),None)/j for j in (1,2,3,5,8)]
 vel=np.median(velocities,axis=0)
 center=np.median(vel,axis=(0,1))
 local=cv.GaussianBlur(vel-center,(9,9),2)
 new=[]
 for i in range(1,13):
  offset=(.8*local+.2*d)*sum(.965**k for k in range(i))+(.75*center+.25*last)*sum(.94**k for k in range(i))
  new.append(project(b,offset.astype(np.float32),1))
 return [[b]*12,old,new]
def score(fs,truth):
 return np.array([metrics(a,b)[:2] for a,b in zip(fs,truth)])
results={}
for start in (224,160,265):
 context=list(dev[start:start+60:5])
 pred=forecast(context)
 truth=list(dev[start+60:start+120:5])
 scores={k:score(seq,truth) for k,seq in zip(['freeze','adapter','hybrid'],pred)}
 results[start]={k:v.tolist() for k,v in scores.items()}
 print(start,{k:v.mean(0) for k,v in scores.items()},flush=True)
 if start==224:
  def row(i):
   a=np.hstack([cv.resize(seq[i],(448,252),interpolation=cv.INTER_AREA) for seq in [truth,*pred[1:]]])
   a=cv.copyMakeBorder(a,34,0,0,0,cv.BORDER_CONSTANT,value=(30,25,20))
   for j,label in enumerate(['Reference','Previous adapter','Hybrid motion']):
    cv.putText(a,label+'   +'+str(i+1),(448*j+10,23),0,.58,(255,255,255),1,cv.LINE_AA)
   return a
  def export(name,seq,fps):
   w=ff.write_frames(str(out/name),seq[0].shape[1::-1],fps=fps,pix_fmt_in='bgr24',codec='libx264',quality=9,macro_block_size=1)
   w.send(None)
   for f in seq:w.send(f.tobytes())
   w.close()
  export('preview.mp4',[row(i) for i in range(12)],3)
  export('continuation.mp4',context+pred[-1],12)
  cv.imwrite(str(out/'comparison.jpg'),np.vstack([row(i) for i in (0,5,11)]))
(out/'frames.json').write_text(json.dumps(results,indent=2))
