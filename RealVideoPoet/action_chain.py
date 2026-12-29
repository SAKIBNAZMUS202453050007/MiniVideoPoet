from action_eval import *
def sha():return hashlib.sha256(Path('videopoet.pt').read_bytes()).hexdigest()
sig=sha()
m.load_state_dict(torch.load('videopoet.pt',map_location=device,weights_only=True))
ids=torch.tensor(np.load('real_eval.npz')['ids'],device=device)
assert torch.equal(y[ids],torch.arange(54,device=device)) and val[ids.cpu().numpy()].all()
vq=load(VQVAE,'vqvae64.pt')
def gen(pre,tag):
 s=F.pad(pre,(1,0),value=512)
 while s.size(1)<=256:
  v,k=m(s,emb,tag)[:,-1,:512].topk(32)
  s=torch.cat([s,k.gather(1,torch.multinomial((v/.65).softmax(1),1))],1)
 return s[:,1:].reshape(54,4,64)
def score(a,b):
 v=(a.reshape(54,-1,8,8)[:,:,:,4:]==b.reshape(54,-1,8,8)[:,:,:,4:]).float()
 return v.mean((1,2,3)).cpu().numpy()
allruns=[]
for seed in (17,28,39):
 torch.manual_seed(seed)
 ref=x[ids,:12];out=gen(ref[:,0],1)
 for k in range(4):
  out=torch.cat([out,gen(out[:,-2:].reshape(54,128),2)[:,2:]],1)
 l=out[:,-4:].reshape(54,4,8,8)[:,:,:,:4]
 r=gen(l.reshape(54,128),3).flatten(1)[:,128:].reshape(54,4,8,4)
 restored=torch.cat([l,r],3).reshape(54,4,64)
 allruns.append(np.stack([score(out[:,1:4],ref[:,1:4]),score(out[:,4:8],ref[:,4:8]),score(out[:,8:],ref[:,8:]),score(restored,ref[:,8:])]))
 if seed==17:np.savez(o/'chain.npz',out=out.cpu(),ref=ref.cpu(),edited=restored.cpu())
 print(seed,np.mean(allruns[-1],1),flush=True)
assert sha()==sig
np.save(o/'stages.npy',allruns);(o/'chain_sha256.txt').write_text(sig)
