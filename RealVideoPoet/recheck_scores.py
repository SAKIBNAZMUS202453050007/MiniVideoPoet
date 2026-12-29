from model import *
import csv
scores=list(csv.DictReader(open('Model_Graphs/scores.csv')))
obs=json.load(open('Model_Graphs/observations.json'))
out={}
with torch.inference_mode():
 x,y,s,t=data()
 for k,row in zip(KINDS,scores):
  assert row['model']==k
  net=Decoder(k).eval().to(device)
  net.load_state_dict(torch.load(k+'.pt',map_location=device,weights_only=True))
  log=json.load(open(k+'.json'))
  assert log['history']==obs['hist'][k] and log['steps']==1500
  out[k]={}
  for split,mask in [('validation',~s),('train',s)]:
   count=torch.zeros((512,512),dtype=torch.int64)
   ids=torch.where(mask&(y!=54))[0];loss=0
   for a in ids.split(32):
    target=x[a,:4].flatten(1)
    pred=net(F.pad(target[:,:-1],(1,0),value=512),t[y[a]])
    loss+=F.cross_entropy(pred.transpose(1,2),target,reduction='sum').item()
    if split=='validation':
     count+=torch.bincount((target*512+pred.argmax(-1)).flatten().cpu(),minlength=512**2).reshape(512,512)
   loss/=len(ids)*256
   out[k][split]=loss
   if split=='validation':
    ref=np.loadtxt('Confusion_Matrices/'+k+'_512.csv',delimiter=',',skiprows=1,dtype=int)[:,1:]
    out[k]['matrix_L1']=int(abs(count.numpy()-ref).sum())
   assert abs(loss-float(row[split]))<.001
  print(k,out[k],flush=True)
Path('Recheck.json').write_text(json.dumps(out,indent=2))
