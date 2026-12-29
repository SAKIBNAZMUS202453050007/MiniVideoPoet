from action_train import *
import sys,os,cv2 as cv
os.environ['HF_HUB_OFFLINE']='1'
sys.path.insert(0,'vendor')
import imageio_ffmpeg as ff
from media import load,VQVAE
from transformers import AutoTokenizer,T5EncoderModel
torch.set_grad_enabled(False)
def select(p):
 m.load_state_dict(torch.load(p/'decoder.pt',weights_only=True,map_location=device));m.eval()
def test(ids,condition):
 vals=[]
 for ii in ids.split(32):
  target=x[ii,:4].flatten(1);pred=logits(target,condition[y[ii]])
  vals.append(torch.stack([(pred.argmax(-1)==target).float().mean(1),F.cross_entropy(pred.transpose(1,2),target,reduction='none').mean(1)],1))
 return torch.cat(vals).cpu().numpy()
def sample(cond,seed):
 torch.manual_seed(seed)
 seq=torch.empty((len(cond),0),device=device,dtype=torch.long)
 for block in range(5):
  window=seq[:,-128:];ids=F.pad(window,(1,0),value=512)
  for i in range(256-window.size(1)):
   v,k=m(ids,cond,0)[:,-1,:512].topk(32)
   tok=k.gather(1,torch.multinomial((v/.9).softmax(1),1))
   ids=torch.cat([ids,tok],1)
  seq=torch.cat([seq,ids[:,1+window.size(1):]],1)
 return seq.view(len(cond),12,64)
def decode(q):
 out=[]
 for z in q.reshape(-1,8,8).split(24):
  out.append(((vq.decode_ids(z)+1)*127.5).clamp(0,255).byte().permute(0,2,3,1).cpu().numpy())
 return np.concatenate(out).reshape(-1,12,64,64,3)
def video(name,frames,labs):
 w=ff.write_frames(str(o/(name+'.mp4')),(1920,1080),fps=6,codec='libx264',quality=8,macro_block_size=1,output_params=['-preset','veryfast']);w.send(None)
 for i in range(12):
  f=np.full((1080,1920,3),245,np.uint8)
  for k,s in enumerate(labs):
   xx=30+k%3*630;yy=12+k//3*356
   f[yy:yy+316,xx:xx+316]=cv.resize(frames[k,i],(316,316),interpolation=cv.INTER_CUBIC)
   for j,line in enumerate(s.split('|')):cv.putText(f,line,(xx+327,yy+122+j*34),0,.68,(28,39,54),1,cv.LINE_AA)
   cv.putText(f,'64 x 64 source',(xx+327,yy+240),0,.53,(92,92,92),1,cv.LINE_AA)
  w.send(f.tobytes())
  if i==5:cv.imwrite(str(o/(name+'.png')),f[:,:,::-1])
 w.close()
if __name__=='__main__':
 ix=torch.tensor(np.where(val)[0],device=device)
 checks={}
 for pct in (100,25,50):
  path=o if pct==100 else o/str(pct)
  select(path)
  checks[str(pct)]=test(ix,emb)
  print(pct,[checks[str(pct)][v].mean(0) for v in [seen[val],~seen[val]]],flush=True)
 select(o)
 for key,cond in [('zero',emb*0),('rotated',emb.roll(1,0))]:checks[key]=test(ix,cond)
 np.savez(o/'test.npz',seen=seen[val],**checks)
 phrases=['A brush shades|a person’s eyelid','An athlete jumps|and dunks a ball','A bowling ball|rolls toward pins','Two fencers duel|on a strip','An athlete clears|a high bar','A paddler moves|through a river','A chef spins|pizza dough','A couple dances|a salsa turn','A person performs|slow tai chi']
 phrases[0]='A brush shades|an eyelid'
 tk=AutoTokenizer.from_pretrained('t5-small',local_files_only=True)
 encoder=T5EncoderModel.from_pretrained('t5-small',local_files_only=True).eval()
 alt=torch.cat([F.normalize(encoder(**tk(t.replace('|',' '),return_tensors='pt')).last_hidden_state.mean(1)) for t in phrases]).to(device)
 vq=load(VQVAE,'vqvae64.pt')
 clips=[]
 for seed in (17,28,39):
  orig=sample(emb,seed)
  novel=sample(alt,seed)
  clips.append(decode(torch.cat([orig,novel])))
  print(seed,flush=True)
 np.save(o/'generated.npy',np.stack(clips));(o/'novel.json').write_text(json.dumps(phrases))
 video('UnseenActions',clips[0][:54:6],[p.replace('a person doing ','') for p in prompts[::6]])
 video('NewPrompts',clips[0][54:],phrases)
