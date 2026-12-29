"""Recurrent baselines using the exact real-video trainer and split in model.py."""
import torch,model
from torch import nn
import torch.nn.functional as F
from pathlib import Path
class Recurrent(nn.Module):
    def __init__(self,kind):
        super().__init__()
        assert kind in ['gru','lstm']
        w=160
        self.token=nn.Embedding(513,w)
        self.text=nn.Linear(512,w)
        self.core={'gru':nn.GRU,'lstm':nn.LSTM}[kind](w,w,3,batch_first=True)
        self.head=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,512))
        with torch.no_grad():self.token.weight.mul_(.15)
    def forward(self,ids,text,task=0):
        prev=F.pad(ids,(64,0),value=512)[:,:ids.size(1)]
        h=self.token(ids)+self.token(prev)+self.text(text*12)[:,None,:]
        return self.head(self.core(h)[0])
if __name__=='__main__':
    assert torch.cuda.is_available()
    model.KINDS=[k for k in ['gru','lstm'] if not Path(k+'.pt').exists() and not Path(k+'.json').exists()]
    model.Decoder=Recurrent
    model.train(1500)
