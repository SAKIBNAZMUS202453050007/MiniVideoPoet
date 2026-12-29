from bridge import *
@torch.inference_mode()
def fill(left,right,cond,restricted=True):
 n=len(left)
 seq=F.pad(torch.cat([left,right]),(1,0),value=512)
 for j in range(64):
  a,b=model(seq,cond.repeat(2,1),1)[:,-1,:512].float().chunk(2)
  score=a+b
  if restricted:
   choices=torch.stack((left[:,j],right[:,j]),1)
   tok=choices.gather(1,score.gather(1,choices).argmax(1,keepdim=True))
  else:tok=score.argmax(1,keepdim=True)
  seq=torch.cat([seq,tok.repeat(2,1)],1)
 return seq[:n,-64:]
def expand(keys,cond):
 out=[keys[:,0]]
 for k in range(keys.shape[1]-1):
  out.extend([fill(keys[:,k],keys[:,k+1],cond),keys[:,k+1]])
 return torch.stack(out,1)
if __name__=='__main__':
 use=~train.clone();use[idx]=False
 ids=torch.where(use)[0];assert len(ids)==1852
 assert not train[ids].any()
 # Three frames in the first four-frame window. Target index 1 remains hidden.
 left,right=x[ids,0],x[ids,2];cond=text[y[ids]]
 def batch(mode):
  return torch.cat([fill(l,r,t,mode) for l,r,t in zip(left.split(96),right.split(96),cond.split(96))])
 z=batch(True);raw=batch(False)
 print('done single',flush=True)
 # Fixed subset of 54 unseen clips (second validation clip per class)
 chosen=torch.cat([torch.where(y[ids]==k)[0][:1] for k in range(54)])
 anchors=x[ids[chosen],:13:4]
 inter=expand(anchors,cond[chosen])
 dense=expand(inter,cond[chosen])
 assert torch.equal(dense[:,::4],anchors)
 assert before==fingerprint()
 np.savez(o/'test.npz',ids=ids.cpu().numpy(),restricted=z.cpu().numpy(),free=raw.cpu().numpy(),chosen=chosen.cpu().numpy(),dense=dense.cpu().numpy())
 print([float((a==x[ids,1]).float().mean()) for a in [left,right,raw,z]],flush=True)
