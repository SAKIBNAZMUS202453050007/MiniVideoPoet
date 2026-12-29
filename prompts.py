"""Frozen SmolLM2. Rank requests under candidate captions, without parsing generated prose."""
import re,json,sys
from pathlib import Path
from functools import lru_cache
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
ROOT=Path(__file__).resolve().parent
MODEL='HuggingFaceTB/SmolLM2-135M-Instruct'
@lru_cache(maxsize=1)
def engine():
    source=str(ROOT/'verified_llm')
    tok=AutoTokenizer.from_pretrained(source,local_files_only=True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    net=AutoModelForCausalLM.from_pretrained(source,local_files_only=True,dtype=torch.float32).eval().to(device)
    return tok,net

@torch.inference_mode()
def rank(request,choices):
    tok,net=engine()
    if not request.strip() or len(request)>240: raise ValueError('Provide 1 to 240 characters')
    target=tok.encode(' '+request.strip(),add_special_tokens=False)
    if not target:raise ValueError('Empty tokens')
    scores=[]
    for start in range(0,len(choices),8):
        seq=[tok.encode('Video category: '+x+'. Description:',add_special_tokens=False)+target for x in choices[start:start+8]]
        size=max(map(len,seq))
        ids=torch.tensor([r+[tok.eos_token_id]*(size-len(r)) for r in seq],device=net.device)
        logits=net(ids,use_cache=False).logits
        for r,z in zip(seq,logits):
            loss=torch.nn.functional.cross_entropy(z[len(r)-len(target)-1:len(r)-1],torch.tensor(target,device=net.device))
            scores.append(-loss.item())
    return sorted(zip(choices,scores),key=lambda pair:-pair[1])

def translate(requests):
    labels=torch.load(ROOT/'runs/shared/codes_train.pt',map_location='cpu',weights_only=True)['captions']
    options=sorted({s.removeprefix('a ').removesuffix(' moving') for s in labels})
    results=[]
    for request in requests:
        normalized=re.sub(r'\b[0-9]\b',lambda m:'zero one two three four five six seven eight nine'.split()[int(m[0])],request)
        hits=[s for s in options if len(s)==1 and (re.search(r'\b(?:letter|character)\s+'+s+r'\b',normalized,re.I) or normalized.strip()==s)]
        hits += [s for s in options if len(s)>1 and re.search(r'\b'+s+r'\b',normalized,re.I)]
        if len(hits)!=1: raise ValueError('Name one known shape, digit or explicit letter A-J')
        ranked=rank(normalized,options)
        match=hits[0]
        results.append(dict(request=request,reply=match,caption=f'a {match} moving',llm_top=ranked[0][0],method='explicit vocabulary guard with SmolLM2 ranking'))
    return results

def action(request):
    names=json.loads((ROOT/'RealVideoPoet/ucf128_info.json').read_text())['class_names']+['Walking']
    labels=[re.sub('([a-z])([A-Z])',r'\1 \2',x).lower() for x in names]
    ranked=rank(request,labels)
    exact=[lab for lab in labels if re.search(r'\b'+re.escape(lab)+r'\b', request,re.I)]
    exact=[lab for lab in exact if not any(lab!=other and lab in other for other in exact)]
    pick=exact[0] if len(exact)==1 else ranked[0][0]
    options=list(dict.fromkeys([pick]+[lab for lab,_ in ranked[:3]]))
    mapped=[names[labels.index(lab)] for lab in options]
    return dict(request=request,action=mapped[0],options=mapped,method='exact' if len(exact)==1 else 'SmolLM2',llm_top=names[labels.index(ranked[0][0])],top3=ranked[:3])
if __name__=='__main__':
    requests=sys.argv[1:] or ['Animate a circle','Make a square move','Show a moving triangle','Animate the number seven']
    output=dict(model=MODEL,prompts=translate(requests))
    print(output)
    (ROOT/'runs/prompts.json').write_text(json.dumps(output,indent=2))
