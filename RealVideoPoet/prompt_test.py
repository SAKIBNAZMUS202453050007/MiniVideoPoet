"""Paired prompt sensitivity on familiar actions, not unseen-class generation."""
from model import *
from media import load
from transformers import AutoTokenizer,T5EncoderModel
@torch.inference_mode()
def run():
    x,y,train,base=data()
    classes=json.loads(Path('ucf128_info.json').read_text())['class_names']
    phrases={'Basketball':'An athlete dribbles a ball on the court','IceDancing':'Two skaters glide together on the ice','Kayaking':'A paddler moves a small boat through water','PlayingCello':'A seated musician draws a bow across cello strings'}
    tok=AutoTokenizer.from_pretrained('t5-small')
    enc=T5EncoderModel.from_pretrained('t5-small').eval()
    alt=torch.cat([F.normalize(enc(**tok(s,return_tensors='pt')).last_hidden_state.mean(1)) for s in phrases.values()]).to(device)
    idx=[classes.index(c) for c in phrases]
    results={}
    for k in KINDS:
        net=load(lambda:Decoder(k),k+'.pt')
        results[k]={}
        for name,bank in [('original',base[idx]),('paraphrase',alt)]:
            margins=[]
            for j,c in enumerate(idx):
                target=x[(~train)&(y==c),:4].flatten(1)
                assert len(target)>0
                rows=[]
                for t in target.split(8):
                    ids=F.pad(t[:,:-1],(1,0),value=512)
                    rows.append(torch.stack([F.cross_entropy(net(ids,b.expand(len(t),-1)).transpose(1,2),t,reduction='none').mean(1) for b in bank],1))
                scores=torch.cat(rows)
                margins.append(((scores.sum(1)-scores[:,j])/3-scores[:,j]).cpu())
            m=torch.cat(margins)
            results[k][name]=dict(clips=len(m),mean_wrong_minus_correct_nll=m.mean().item(),win_fraction=(m>0).float().mean().item())
            print(k,name,len(m),round(m.mean().item(),5),round((m>0).float().mean().item(),3),flush=True)
    Path('prompt_test.json').write_text(json.dumps(dict(phrases=phrases,results=results),indent=2))
if __name__=='__main__':run()
