from direct_study import *
from media import load,VQVAE
from skimage.metrics import structural_similarity as sim
vq=load(VQVAE,'vqvae64.pt')
cap=cv.VideoCapture('Kaggle_output/KobeWalk.mp4')
frames=[cap.read()[1] for _ in range(61)]
anchors=frames[::4]
rgb=np.stack([cv.resize(f,(64,64),interpolation=cv.INTER_AREA)[:,:,::-1] for f in anchors])
with torch.no_grad():
 ids=vq.encode(torch.tensor(rgb.copy(),device=device).permute(0,3,1,2).float()/127.5-1).reshape(16,64)
 c=text[54:55].expand(15,-1)
 z=infer(ids[:-1],ids[1:],c)
 mid=fill(ids[:-1],ids[1:],c)
 old=torch.stack([fill(ids[:-1],mid,c),mid,fill(mid,ids[1:],c)],1)
 def decode(a):
  return ((vq.decode_ids(a.reshape(-1,8,8))+1)*127.5).clamp(0,255).byte().permute(0,2,3,1).cpu().numpy()[:,:,:,::-1].copy()
 raw=decode(old);new=decode(z)
assert before==fingerprint()
grid=np.stack(np.meshgrid(np.arange(640),np.arange(360)),2).astype('f')
dis=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
def gray(a):return cv.cvtColor(a,6)
def sm(a):return cv.resize(gray(a),(640,360),interpolation=cv.INTER_AREA)
def warp(a,f):return cv.remap(a,cv.resize(f,(1280,720))*2+.5,None,cv.INTER_CUBIC,borderMode=cv.BORDER_REFLECT_101)
def mix(a,b,w):return np.rint(a*(1-w)+b*w).clip(0,255).astype('uint8')
def writer(name,size):
 w=ff.write_frames(str(folder/(name+'.mp4')),size,fps=12,pix_fmt_in='bgr24',codec='libx264',quality=9,macro_block_size=1);w.send(None);return w
writers=[writer(n,(1280,720)) for n in ['Hybrid','Flow','TokenDetail']]
preview=writer('Comparison',(1280,788))
def panel(seq,i):
 out=np.full((788,1280,3),23,np.uint8)
 for j,(a,name) in enumerate(zip(seq,['Reference','Direct VQ (64 x 64)','Decoder + anchor detail','Decoder + flow + anchor detail'])):
  x=j%2*640;y=j//2*394
  out[y+34:y+394,x:x+640]=cv.resize(a,(640,360),interpolation=cv.INTER_AREA)
  cv.putText(out,name,(x+12,y+24),0,.58,(235,235,235),1,cv.LINE_AA)
 cv.putText(out,'Anchor' if i%4==0 else 'Hidden '+str(i),(509,24),0,.56,(86,215,245),1,cv.LINE_AA)
 preview.send(out.tobytes())
 if i==30:cv.imwrite(str(folder/'Preview.jpg'),out)
def submit(seq):
 for w,f in zip(writers,seq):w.send(f.tobytes())
results=[]
for i,(a,b) in enumerate(zip(anchors,anchors[1:])):
 submit([a]*3);panel([a]*4,4*i)
 ab=dis.calc(sm(a),sm(b),None);ba=dis.calc(sm(b),sm(a),None)
 for j,t in enumerate([.25,.5,.75]):
  u=grid-t*(1-t)*ab+t*t*ba
  v=grid+(1-t)**2*ab-t*(1-t)*ba
  l=warp(a,u);r=warp(b,v)
  vote=torch.where(ids[i]==ids[i+1],t,(z[i,j]==ids[i+1]).float()).cpu().numpy().reshape(8,8)
  p=cv.resize(vote,(1280,720),interpolation=cv.INTER_LINEAR)[:,:,None]
  detail=mix(a,b,p)
  flow=mix(l,r,t)
  diff=np.abs(l.astype('f')-r).mean(2,keepdims=True)
  w=t+np.clip(diff/32,0,1)*(p-t)
  hybrid=mix(l,r,w)
  submit([hybrid,flow,detail])
  ix=4*i+j+1;truth=frames[ix];panel([truth,new[i*3+j],detail,hybrid],ix)
  scores=[]
  for f in [a if t<=.5 else b,cv.resize(raw[i*3+j],(1280,720)),cv.resize(new[i*3+j],(1280,720)),detail,flow,hybrid]:
   scores.append([cv.PSNR(f,truth),sim(sm(f),sm(truth),data_range=255)])
  results.append(scores)
submit([anchors[-1]]*3);panel([anchors[-1]]*4,60)
for w in writers+[preview]:w.close()
print(np.mean(results,0),flush=True)
(folder/'metrics.json').write_text(json.dumps(dict(method=['Nearest','Recursive','Direct','Detail','Flow','Hybrid'],scores=results)))
