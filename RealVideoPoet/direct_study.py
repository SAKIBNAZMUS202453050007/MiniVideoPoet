from zero_chain import *
folder=Path('DirectStudy');folder.mkdir(exist_ok=True)
@torch.inference_mode()
def direct(l,r,c,t):
 n=len(l)
 s=F.pad(torch.cat((l,r)),(1,0),value=512)
 for j in range(64):
  a,b=model(s,c.repeat(2,1),1)[:,-1,:512].float().chunk(2)
  choices=torch.stack([l[:,j],r[:,j]],1)
  logits=(a+b).gather(1,choices)
  logits[:,0]+=4*(1-2*t)*2
  pick=choices.gather(1,logits.argmax(1,keepdim=True))
  s=torch.cat([s,pick.repeat(2,1)],1)
 return s[:n,-64:]
def infer(l,r,c):
 return torch.stack([direct(l,r,c,t) for t in (.25,.5,.75)],1)
if __name__=='__main__':
 test=np.load('ZeroShot/test.npz')
 ids=torch.tensor(test['ids'],device=device)
 ids=ids[torch.tensor(test['chosen'],device=device)]
 assert not train[ids].any()
 ref=x[ids,:13]
 anchors=ref[:,::4]
 c=text[y[ids]].repeat_interleave(3,dim=0)
 l,r=[q.reshape(-1,64) for q in (anchors[:,:-1],anchors[:,1:])]
 z=torch.cat([infer(a,b,d) for a,b,d in zip(l.split(54),r.split(54),c.split(54))]).reshape(54,9,64)
 k=[1,2,3,5,6,7,9,10,11]
 old=torch.tensor(test['dense'][:,k],device=device)
 near=ref[:,[0,0,4,4,4,8,8,8,12]]
 assert before==fingerprint()
 np.savez(folder/'compare.npz',ids=ids.cpu(),truth=ref[:,k].cpu(),near=near.cpu(),old=old.cpu(),new=z.cpu())
 for a in (near,old,z):
  print((a==ref[:,k]).float().mean().item(),(a==ref[:,k]).float().reshape(54,3,3,64).mean((0,1,3)))
