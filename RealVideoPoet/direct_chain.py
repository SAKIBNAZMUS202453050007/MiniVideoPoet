from bridge import *
from media import load,VQVAE
vq=load(VQVAE,'vqvae64.pt')
@torch.inference_mode()
def run():
 im=cv.imread('Chain/input.png')
 rgb=cv.resize(im,(64,64),interpolation=cv.INTER_AREA)[:,:,::-1].copy()
 initial=vq.encode(torch.tensor(rgb,device=device).permute(2,0,1)[None].float()/127.5-1).reshape(1,64)
 cond=text[54:55]
 def generate(prefix,tag):
  seq=F.pad(prefix,(1,0),value=512)
  while seq.size(1)<=256:
   logits=model(seq,cond,tag)[:,-1,:512]
   token=torch.multinomial((logits/.65).softmax(1),1)
   seq=torch.cat([seq,token],1)
  return seq[:,1:]
 torch.manual_seed(71)
 animation=generate(initial,1).reshape(4,64)
 continuation=generate(animation[-2:].reshape(1,128),2).reshape(4,64)
 assert torch.equal(animation[-2:],continuation[:2])
 full=torch.cat([animation,continuation[2:]])
 for i in range(3):
  full=torch.cat([full,generate(full[-2:].reshape(1,128),2).reshape(4,64)[2:]])
 left=full[-4:].reshape(4,8,8)[:,:,:4]
 right=generate(left.reshape(1,128),3)[:,128:].reshape(4,8,4)
 edit=torch.cat([left,right],2)
 assert torch.equal(edit[:,:,:4],left) and before==fingerprint()
 np.savez(o/'chain_tokens.npz',original=full.cpu().numpy(),edit=edit.cpu().numpy())
 def decode(a):
  f=vq.decode_ids(a.reshape(-1,8,8))
  return ((f+1)*127.5).clamp(0,255).byte().permute(0,2,3,1).cpu().numpy()[:,:,:,::-1].copy()
 base=decode(full);edited=decode(edit)
 w=ff.write_frames(str(o/'one_decoder.mp4'),(768,320),fps=2,pix_fmt_in='bgr24',codec='libx264',quality=9,macro_block_size=1);w.send(None)
 rows=[]
 for j,f in enumerate(base):
  a=np.full((320,768,3),28,np.uint8)
  for i,(label,z) in enumerate([('Source image',im),('Image to video' if j<4 else 'Continuation',f),('Right half predicted',edited[j-8] if j>=8 else None)]):
   if z is None:continue
   a[32:288,i*256:(i+1)*256]=cv.resize(z,(256,256),interpolation=cv.INTER_CUBIC)
   cv.putText(a,label,(i*256+8,22),0,.61,(244,244,244),1,cv.LINE_AA)
  cv.putText(a,'Frame '+str(j+1)+' / 12     '+('Observed token grid' if not j else 'Generated'),(12,310),0,.56,(142,222,241),1,cv.LINE_AA)
  w.send(a.tobytes())
  if j in (3,8,11):rows.append(cv.resize(a,(384,160)))
 w.close();cv.imwrite(str(o/'chain.jpg'),np.vstack(rows))
run()
