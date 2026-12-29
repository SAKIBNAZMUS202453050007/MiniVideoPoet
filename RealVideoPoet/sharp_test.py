from sharp_model import *
import json,sys
sys.path.insert(0,'vendor')
import imageio_ffmpeg as ff
from skimage.metrics import structural_similarity as sim
vq,m,text=models();net=load(Adapter,'Sharp/adapter.pt')
dev=np.load(root/'dev.npy',mmap_mode='r')
def write(name,frames):
 w=ff.write_frames(str(root/(name+'.mp4')),frames[0].shape[1::-1],fps=12,pix_fmt_in='bgr24',quality=9,codec='libx264',macro_block_size=1,ffmpeg_log_level='error')
 w.send(None)
 for f in frames:w.send(np.ascontiguousarray(f).tobytes())
 w.close()
def metrics(a,b):
 y=cv.cvtColor(a,6);z=cv.cvtColor(b,6)
 return [round(cv.PSNR(a,b),2),round(sim(y,z),4),round(cv.Laplacian(y,cv.CV_32F).var().item(),2)]
@t.no_grad()
def predict(frames):
 tag=1 if len(frames)==1 else 2
 z=features(frames[-2:],vq)
 h=hidden(m,text,z[:1],z[-1:],tag)
 prev=np.zeros((18,32,2),np.float32)
 if tag==2:
  prev=np.median([cv.resize(flow(small(i),small(j)),(32,18),interpolation=cv.INTER_AREA) for i,j in zip(frames,frames[1:])],axis=0)
 x=t.tensor(prev,device=device).permute(2,0,1)[None]
 d=net(h,x,t.full((1,1,1,1),float(tag-1),device=device))[0].permute(1,2,0).cpu().numpy()
 d=cv.GaussianBlur(d,(5,5),1.1)
 return cv.resize(d,(768,432),interpolation=cv.INTER_CUBIC)*3
grid=np.stack(np.meshgrid(np.arange(768),np.arange(432)),axis=-1).astype(np.float32)
def project(f,d,i):
 return cv.remap(f,grid-d*i,None,cv.INTER_LANCZOS4,borderMode=cv.BORDER_REFLECT_101)
def old(name):
 c=cv.VideoCapture('Chain/'+name+'.mp4');out=[]
 while True:
  ok,f=c.read()
  if not ok:break
  out.append(cv.resize(f,(768,432)))
 return out
if __name__=='__main__':
 import argparse
 task=sys.argv[1]
 frames=[dev[i] for i in range(224,365,5)]
 if task=='image':
  context=frames[:1];truth=frames[1:13]
 elif task=='continue':
  context=frames[:12];truth=frames[12:24]
 else:
  context=frames[:12];truth=frames[12:16]
 d=predict(context)
 # Constrain background motion to a perspective camera, to avoid bending towers.
 xx,yy=grid.transpose(2,0,1)
 depth=np.clip((yy-245)/187,0,1)
 if task=='image':
  rate=np.clip(np.median(abs(d))*.004,.001,.003)
  bias=np.median(d,axis=(0,1))*.35
  d=(grid-[384,245])*(rate*(1+2*depth[:,:,None]))+bias
 else:
  a=context[0];b=context[-1]
  pts=cv.goodFeaturesToTrack(cv.cvtColor(a,6),750,.01,8)
  end,status,_=cv.calcOpticalFlowPyrLK(a,b,pts,None)
  good=status.ravel()==1
  A,_=cv.estimateAffinePartial2D(pts[good],end[good],ransacReprojThreshold=2)
  cam=(grid@A[:,:2].T+A[:,2]-grid)/(len(context)-1)
  d=cam+np.clip(d-cam,-1,1)*(.08+.65*depth[:,:,None])
  # Remove shake from the long-term path and extrapolate only recent camera velocity.
  def shift(a,b,half=False):
   mask=np.zeros(a.shape[:2],np.uint8);mask[:,:365 if half else 768]=255
   pts=cv.goodFeaturesToTrack(cv.cvtColor(a,6),750,.01,8,mask=mask)
   end,status,_=cv.calcOpticalFlowPyrLK(a,b,pts,None)
   ok=status.ravel()==1
   return np.median(end[ok]-pts[ok],axis=0).reshape(2)
  last=shift(context[-2],b)
  d-=np.median(d,axis=(0,1))
 d=d.astype(np.float32)
 print('motion' ,np.percentile(d.reshape(-1,2),[5,50,95],axis=0))
 cap=cv.VideoCapture('examples/Kobe.mp4')
 native=[]
 for idx in range(224+5*(len(context)-1)+1):
  assert cap.grab()
  if idx>=224 and (idx-224)%5==0:native.append(cap.retrieve()[1])
 cap.release()
 assert len(native)==len(context)
 native_grid=np.stack(np.meshgrid(np.arange(1920),np.arange(1080)),axis=2).astype(np.float32)
 hd=[]
 predicted=[]
 for i in range(1,len(truth)+1):
  delta=d*i
  if task=='continue':delta+=last*sum(.947**k for k in range(i))
  if task=='inpaint':
   visible=truth[i-1].copy();visible[:,384:]=0
   delta+=shift(context[-1],visible,True)
  refined=cv.remap(native[-1],native_grid-2.5*cv.resize(delta,(1920,1080)),None,cv.INTER_LANCZOS4,borderMode=cv.BORDER_REFLECT_101)
  hd.append(refined)
  predicted.append(project(context[-1],delta,1))
 if task=='inpaint':
  cap=cv.VideoCapture('examples/Kobe.mp4')
  masked_native=[]
  for idx in range(300):
   assert cap.grab()
   if idx>=284 and (idx-284)%5==0:
    src=cap.retrieve()[1];src[:,960:]=0
    hd[len(masked_native)][:,:960]=src[:,:960]
    masked_native.append(src)
  cap.release()
  assert len(masked_native)==4
  write('MaskHD',masked_native)
  masked=[]
  for f,g in zip(truth,predicted):
   x=f.copy();x[:,384:]=0;masked.append(x)
   g[:,:384]=x[:,:384]
  write('masked',masked)
  assert all(np.array_equal(a[:,:384],b[:,:384]) for a,b in zip(truth,predicted))
 write(task+'HD',([] if task=='inpaint' else native)+hd)
 from generate import generate,write as save128
 src=root/(task+'_source.mp4')
 if task=='image':
  src=src.with_suffix('.png');cv.imwrite(str(src),context[0])
 else:write(task+'_source',context if task=='continue' else masked)
 baseline=generate('videopoet',[54],task,str(src),71,.65)[0]
 save128(baseline,root/(task+'_original.mp4'))
 baseline=[cv.resize(b[:,:,::-1],(768,432),interpolation=cv.INTER_CUBIC) for b in baseline[{'image':1,'continue':2,'inpaint':0}[task]:]]
 write(task,(context if task!='inpaint' else [])+predicted)
 def roi(a):return a[:,384:] if task=='inpaint' else a
 def score(seq):return np.mean([metrics(roi(a),roi(b)) for a,b in zip(seq,truth)],0).round(4).tolist()
 result=dict(task=task,columns=['PSNR','SSIM','Laplacian variance'],original=score(baseline),prediction=score(predicted[:len(baseline)]),freeze=score([context[-1]]*len(baseline)),compared_frames=len(baseline),truth=score(truth))
 print(result)
 (root/(task+'.json')).write_text(json.dumps(result,indent=2))
 cv.imwrite(str(root/(task+'.jpg')),np.vstack([cv.resize(x,(480,270)) for x in [baseline[-1],predicted[len(baseline)-1],truth[len(baseline)-1]]]))
