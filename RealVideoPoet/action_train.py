from model import *
import csv,hashlib
o=Path('ActionHoldout')
a=np.load('codes64.npz')
labels=a['labels'].astype(int)
seen=labels%6!=0
tr=a['split']&seen
val=~a['split']
names=a['names']
groups=lambda f:set(n.rsplit('_c',1)[0] for n in names[f])
assert not groups(tr)&groups(val)
assert not set(labels[tr])&set(labels[~seen])
prompts=json.loads(Path('text_prompts.json').read_text())
with open(o/'split.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['source','action','partition'])
 for i,n in enumerate(names):w.writerow([n,labels[i],'train' if tr[i] else ('seen_eval' if seen[i] else 'unseen_eval') if val[i] else 'excluded'])
print('train, seen, unseen, excluded',*[int(f.sum()) for f in [tr,val&seen,val&~seen,~val&~seen]],flush=True)
x=torch.tensor(a['codes'].astype('int64'),device=device).reshape(-1,16,64)
y=torch.tensor(labels,device=device)
emb=torch.tensor(np.load('text_emb.npy'),device=device).float()
torch.manual_seed(247)
m=Decoder('videopoet').to(device)
def logits(target,cond):
 ids=F.pad(target[:,:-1],(1,0),value=512)
 return m(ids,cond,0)
if __name__=='__main__':
 train=torch.tensor(np.where(tr)[0],device=device)
 opt=torch.optim.AdamW(m.parameters(),lr=.0008)
 sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,2000,eta_min=.00008)
 hist=[];ls=[]
 for i in range(1,2001):
  ix=train[torch.randint(len(train),(12,),device=device)]
  start=torch.randint(13,(12,1),device=device)
  target=x[ix[:,None],start+torch.arange(4,device=device)].flatten(1)
  with torch.autocast('cuda',torch.bfloat16):
   loss=F.cross_entropy(logits(target,emb[y[ix]]).flatten(0,1),target.flatten())
  opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();sch.step();ls.append(loss.item())
  if i%200==0:
   print(i,np.mean(ls),flush=True);hist.append([i,np.mean(ls)]);ls=[]
   np.savetxt(o/'loss.csv',hist,header='step,nll',delimiter=',',comments='')
   torch.save(m.state_dict(),o/'decoder.pt')
