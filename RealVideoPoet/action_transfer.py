from action_train import *
from media import load,VQVAE
import matplotlib.pyplot as plt
torch.set_grad_enabled(False)
o=Path('ActionHoldout')
v=o/'V3'
r=np.load(v/'msvd_eval.npz')
assert r['transfer'].shape==(96,4,3,64,64)
assert json.loads((v/'split.json').read_text())==json.loads(Path('Motion128/results/split.json').read_text())
vq=load(VQVAE,'vqvae64.pt')
m.load_state_dict(torch.load(o/'decoder.pt',map_location=device,weights_only=True));m.eval()
ms=torch.tensor(r['transfer'],device=device).float()/127.5-1
codes=torch.cat([vq.encode(b) for b in ms.flatten(0,1).split(16)]).reshape(96,256)
def test(z):
 out=[]
 for t in z.split(32):
  pred=logits(t,torch.zeros((len(t),512),device=device))
  out.append(torch.stack([(pred.argmax(-1)==t).float().mean(1),F.cross_entropy(pred.transpose(1,2),t,reduction='none').mean(1)],1))
 return torch.cat(out).cpu().numpy()
vals=np.stack([test(x[torch.tensor(np.where(val&seen)[0],device=device),:4].flatten(1)).mean(0),test(x[torch.tensor(np.where(val&~seen)[0],device=device),:4].flatten(1)).mean(0),test(codes).mean(0)])
print(vals);np.savetxt(o/'transfer.csv',vals,delimiter=',',header='accuracy,nll',comments='')
ps=r['psnr'][:,32:];changes=r['changes'][:,32:]
print('PSNR',ps.mean((1,2)),'motion',changes.mean((1,2)))
fig,ax=plt.subplots(figsize=(9.6,5.4))
for i,(lab,col,mark) in enumerate(zip(['Repeat','V1','V2','V3'],['#888888','#1f77b4','#d77c26','#277744'],['o','s','^','x'])):
 diff=(ps[i]-ps[0]).mean(0);ax.plot(range(1,9),diff,marker=mark,label=lab,c=col)
ax.set(xlabel='Predicted frame',ylabel='PSNR gain over repetition (dB)',xticks=range(1,9));ax.set_title('Motion128 on 64 diagnostic MSVD clips',loc='left',pad=12,fontsize=16);ax.legend(ncol=4,frameon=False);ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False);ax.margins(y=.28);fig.tight_layout()
fig.savefig(o/'06_Versions.png',dpi=400);fig.savefig(o/'06_Versions_small.png',dpi=80)
fig,ax=plt.subplots(figsize=(9.6,5.4))
bars=ax.bar(['UCF101 seen','UCF101 unseen','MSVD'],vals[:,0]*100,color='#1f77b4',width=.5);ax.bar_label(bars,fmt='%.2f%%',padding=5)
ax.set_ylim(0,vals[:,0].max()*125);ax.set_ylabel('Exact token matches (%)');ax.set_title('Frozen UCF101 decoder without text conditioning',loc='left',pad=12,fontsize=16);ax.spines[['top','right']].set_visible(False);fig.tight_layout();fig.savefig(o/'07_Transfer.png',dpi=400)
