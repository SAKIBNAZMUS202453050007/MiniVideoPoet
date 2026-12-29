from pathlib import Path
import cv2 as cv,numpy as np,sys,json
sys.path.insert(0,'vendor')
import imageio_ffmpeg as ff
d=Path('HanfuVerified')
def run(src,name,x,y):
 v=cv.VideoCapture(str(src));n=int(v.get(7));assert v.get(5)==12
 roi=np.s_[y:y+100,x:x+130]
 region=np.s_[y-64:y+164,x-64:x+194]
 box=np.s_[64:164,64:194]
 grid=np.indices((228,258),np.float32)[::-1].transpose(1,2,0)
 flow=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
 def warp(a,b):
  delta=flow.calc(cv.cvtColor(a,cv.COLOR_BGR2GRAY),cv.cvtColor(b,cv.COLOR_BGR2GRAY),None)
  coords=grid-delta*.5
  for _ in range(2):coords=grid-.5*cv.remap(delta,coords,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT)
  return cv.remap(a,coords,None,cv.INTER_LANCZOS4,borderMode=cv.BORDER_REFLECT)
 writers=[]
 for label in ['Masked','Repaired']:
  w=ff.write_frames(str(d/(name+label+'.mp4')),(1280,720),fps=12,quality=9,macro_block_size=1,pix_fmt_in='bgr24')
  w.send(None);writers.append(w)
 def send(a,b):
  for w,f in zip(writers,(a,b)):w.send(f.tobytes())
 rows=[];tiles=[]
 a=v.read()[1];send(a,a)
 for i in range(1,n-1,2):
  truth=v.read()[1];b=v.read()[1]
  bad=truth.copy();bad[roi]=0
  left,right=a[region],b[region]
  avg=cv.addWeighted(left,.5,right,.5,0)
  pred=cv.addWeighted(warp(left,right),.5,warp(right,left),.5,0)
  out=bad.copy();out[roi]=pred[box]
  rows.append([cv.PSNR(truth[roi],f[box]) for f in (avg,pred)])
  if i in [11,29,49]:tiles.append(np.hstack([bad[region],np.where(np.pad(np.ones((100,130,1),bool),((64,64),(64,64),(0,0))),avg,truth[region]),out[region],truth[region]]))
  send(bad,out);send(b,b);a=b
 if n%2==0:
  a=v.read()[1];send(a,a)
 v.release()
 for w in writers:w.close()
 for label in ['Masked','Repaired']:
  cap=cv.VideoCapture(str(d/(name+label+'.mp4')))
  assert cap.get(5)==12 and all(cap.read()[0] for _ in range(n)) and not cap.read()[0]
  cap.release()
 sheet=np.vstack(tiles)
 head=np.full((38,sheet.shape[1],3),32,np.uint8)
 for i,t in enumerate(['Masked','Frame average','Optical flow','Reference']):cv.putText(head,t,(i*258+10,26),cv.FONT_HERSHEY_SIMPLEX,.65,(245,245,245),1,cv.LINE_AA)
 cv.imwrite(str(d/(name+'Repair.png')),np.vstack([head,sheet]))
 stats=dict(source=str(src),xywh=[x,y,130,100],frames=len(rows),masked_psnr_db_before_compression=dict(zip(['average','flow'],np.mean(rows,axis=0).tolist())),flow_wins=sum(int(q>p) for p,q in rows),pairs=rows)
 (d/(name+'Repair.json')).write_text(json.dumps(stats,indent=2));print(name,len(rows),stats['masked_psnr_db_before_compression'],stats['flow_wins'])
run(d/'Garden10.mp4','Hanfu',735,385)
run(Path('Kaggle_output/Alpine.mp4'),'Alpine',460,252)
