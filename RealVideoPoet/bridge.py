from model import *
import hashlib,cv2 as cv,sys
sys.path.insert(0,'vendor')
import imageio_ffmpeg as ff
o=Path('ZeroShot');o.mkdir(exist_ok=True)
def fingerprint():return hashlib.sha256(Path('videopoet.pt').read_bytes()).hexdigest()
before=fingerprint()
x,y,train,text=data()
idx=torch.cat([torch.where((~train)&(y==k))[0][:1 if k<54 else 10] for k in range(55)])
assert len(idx)==64 and not train[idx].any()
model=Decoder('videopoet').to(device)
model.load_state_dict(torch.load('videopoet.pt',map_location=device,weights_only=True))
model.eval().requires_grad_(False)
@torch.inference_mode()
def bridge(left,right,cond):
 # A single shared decoder runs twice in a batch, once for each temporal direction.
 n=len(left)
 seq=F.pad(torch.cat([left,right]),(1,0),value=512)
 for j in range(64):
  logits=model(seq,cond.repeat(2,1),1)[:,-1,:512].float()
  a,b=logits.chunk(2)
  tok=((a+b)/2).argmax(-1,keepdim=True)
  seq=torch.cat([seq,tok.repeat(2,1)],1)
 return seq[:n,-64:]
if __name__=='__main__':
 known=x[idx,:15:2]
 target=x[idx,1:15:2]
 pred=[]
 for k in range(7):
  z=bridge(known[:,k],known[:,k+1],text[y[idx]])
  pred.append(z)
  print(k,flush=True)
 pred=torch.stack(pred,1)
 assert before==fingerprint()
 np.savez(o/'tokens.npz',idx=idx.cpu().numpy(),pred=pred.cpu().numpy(),known=known.cpu().numpy(),target=target.cpu().numpy())
 print('left, predicted, right',*[float((z==target).float().mean()) for z in [known[:,:-1],pred,known[:,1:]]])
