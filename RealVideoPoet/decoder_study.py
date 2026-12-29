from media import *
from torch.nn import functional as F
from skimage.metrics import structural_similarity
from generate import write
torch.manual_seed(42)
out=Path('DecoderStudy');out.mkdir(exist_ok=True)
def prep(fr):
 a=np.stack([cv2.resize(x,(64,64),interpolation=cv2.INTER_AREA) for x in fr])
 return torch.tensor(a[:,:,:,::-1].copy(),device=device).permute(0,3,1,2).float()/127.5-1
def sample(path):
 c=cv2.VideoCapture(path);a=[]
 for i in range(240):
  if not c.grab():break
  if i%4==0:a.append(cv2.resize(c.retrieve()[1],(256,144),interpolation=cv2.INTER_AREA))
 c.release();print(path,len(a),flush=True)
 return prep(a)
dev=np.load('Sharp/dev.npy',mmap_mode='r')
train=torch.cat([prep(dev[:150:3])]+[sample(x) for x in ['examples/Tokyo.mp4','examples/NightRoad.mp4','pedestrians.avi','examples/Elephant.mp4']])
train=torch.cat([train,train.flip(3)])
val=sample('examples/DragonDance.mp4')
test=prep(dev[224:344:2])
m=load(VQVAE,'vqvae64.pt')
def feats(x):return torch.cat([m.forward_q(b)[0] for b in x.split(16)])
q,v,w=map(feats,[train,val,test])
def decode(x):
 with torch.no_grad():return torch.cat([m.dec(b) for b in x.split(12)]).clamp(-1,1)
def pix(x):return ((x+1)*127.5).round().byte().permute(0,2,3,1).cpu().numpy()
old=decode(w)
opt=torch.optim.AdamW(m.dec.parameters(),lr=0.00005)
best=float('inf');hist=[]
for i in range(201):
 if i%20==0:
  score=F.mse_loss(decode(v),val).item()
  hist.append([i,score]);print(i,score,flush=True)
  if score<best:
   best=score;step=i;torch.save(m.state_dict(),out/'best.pt')
 if i==200:break
 ids=torch.randint(len(q),(8,))
 y=m.dec(q[ids]);x=train[ids]
 loss=F.mse_loss(y,x)+.05*sum(F.l1_loss(y.diff(dim=j),x.diff(dim=j)) for j in (2,3))
 opt.zero_grad();loss.backward();opt.step()
m=load(VQVAE,out/'best.pt')
a,b,c=map(pix,[test,old,decode(w)])
def score(y):
 return np.mean([[cv2.PSNR(x,z),structural_similarity(x,z,channel_axis=2,data_range=255)] for x,z in zip(a,y)],0).tolist()
res=dict(train_before_flips=len(train)//2,validation=len(val),test=len(a),validation_mse=hist,best_step=step,metrics=['RGB PSNR','RGB SSIM'],baseline=score(b),adapted=score(c))
print(res);(out/'scores.json').write_text(json.dumps(res,indent=2))
frames=np.concatenate([a,b,c],2)
def resize(x):return cv2.resize(x,(768,256),interpolation=cv2.INTER_CUBIC)[:,:,::-1].copy()
cv2.imwrite(str(out/'check.png'),np.vstack([resize(f) for f in frames[::20]]))
import imageio_ffmpeg as ff
writer=ff.write_frames(str(out/'compare.mp4'),(768,256),fps=15,pix_fmt_in='bgr24',codec='libx264',quality=9)
writer.send(None)
for f in frames:
 im=resize(f)
 for j,name in enumerate(['Reference','Original decoder','Adapted decoder']):
  cv2.rectangle(im,(j*256,0),(j*256+168,24),(20,20,20),-1)
  cv2.putText(im,name,(j*256+6,17),0,.52,(255,255,255),1,cv2.LINE_AA)
 writer.send(im.tobytes())
writer.close()
