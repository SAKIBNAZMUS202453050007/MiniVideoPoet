from media import *
from torch.nn import functional as F
from skimage.metrics import structural_similarity
from generate import write
torch.manual_seed(42)
out=Path('DecoderStudy');out.mkdir(exist_ok=True)
def prep(fr):
 a=np.stack([cv2.resize(x,(64,64),interpolation=cv2.INTER_AREA) for x in fr])
 return torch.tensor(a[:,:,:,::-1].copy(),device=device).permute(0,3,1,2).float()/127.5-1
dev=np.load('Sharp/dev.npy',mmap_mode='r')
m=load(VQVAE,'vqvae64.pt')
def reconstruct(x):
 with torch.no_grad():return torch.cat([m.decode_ids(m.encode(b)) for b in x.split(12)]).clamp(-1,1)
def pix(x):return ((x+1)*127.5).round().byte().permute(0,2,3,1).cpu().numpy()
a=dev[224:344:2]
x=torch.tensor(np.stack([cv2.resize(f,(128,128),interpolation=cv2.INTER_AREA) for f in a])[:,:,:,::-1].copy(),device=device).permute(0,3,1,2).float()/127.5-1
lo=reconstruct(prep(a))
sr=load(SuperRes,'sr.pt')
with torch.no_grad():
 b=pix(torch.cat([sr(z,F.interpolate(z,scale_factor=2,mode='bicubic',align_corners=False)) for z in lo.split(8)]).clamp(-1,1))
acc=torch.zeros_like(x);weights=torch.zeros_like(x)
w=torch.hann_window(64,periodic=False,device=device).clamp_min(.03)
win=w[:,None]*w[None,:]
for i in (0,32,64):
 for j in (0,32,64):
  sl=(...,slice(i,i+64),slice(j,j+64))
  acc[sl]+=reconstruct(x[sl])*win
  weights[sl]+=win
a,c=pix(x),pix(acc/weights)
def score(y):
 return np.mean([[cv2.PSNR(x,z),structural_similarity(x,z,channel_axis=2,data_range=255)] for x,z in zip(a,y)],0).tolist()
res=dict(test=60,metrics=['RGB PSNR','RGB SSIM'],baseline=score(b),tiled=score(c),tokens_per_frame=[64,576])
print(res);(out/'tiles.json').write_text(json.dumps(res,indent=2))
frames=np.concatenate([a,b,c],2)
def resize(x):return cv2.resize(x,(768,256),interpolation=cv2.INTER_CUBIC)[:,:,::-1].copy()
cv2.imwrite(str(out/'tiles.png'),np.vstack([resize(f) for f in frames[::20]]))
import imageio_ffmpeg as ff
writer=ff.write_frames(str(out/'tiles.mp4'),(768,256),fps=15,pix_fmt_in='bgr24',codec='libx264',quality=9)
writer.send(None)
for f in frames:
 im=resize(f)
 for j,name in enumerate(['Reference','Original decoder','Tiled VQ']):
  cv2.rectangle(im,(j*256,0),(j*256+168,24),(20,20,20),-1)
  cv2.putText(im,name,(j*256+6,17),0,.52,(255,255,255),1,cv2.LINE_AA)
 writer.send(im.tobytes())
writer.close()
