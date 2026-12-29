from bridge import *
from media import load,VQVAE
import matplotlib.pyplot as plt
data=np.load(o/'test.npz')
ids=data['ids'];z=data['restricted'];r=data['free'];ch=data['chosen'];dense=data['dense']
ref=x[torch.tensor(ids,device=device),:13].cpu().numpy()
def accuracy(pred,target):return np.mean(pred==target,axis=-1)
single=np.stack([accuracy(a,ref[:,1]) for a in (ref[:,0],ref[:,2],r,z)],1)
k=np.array([1,2,3,5,6,7,9,10,11])
target=ref[ch][:,k]
near=ref[ch][:,4*((k+1)//4)]
multi=np.stack([accuracy(a,target) for a in [near,dense[:,k]]],2)
stats=dict(checkpoint=before,single=single.mean(0).tolist(),chain=multi.mean((0,1)).tolist(),stage1=multi[:,1::3].mean((0,1)).tolist(),stage2=multi[:,k%2==1].mean((0,1)).tolist())
print(stats)
(o/'scores.json').write_text(json.dumps(stats,indent=2))
fig,axs=plt.subplots(1,2,figsize=(8,3.5))
for ax,values,labs,title in zip(axs,[stats['single'],stats['chain']],[['Copy left','Copy right','Free','Restricted'],['Nearest','Restricted']],['Single gap (1,852 clips)','Recursive filling (54 clips)']):
 bars=ax.bar(labs,np.array(values)*100,color=['#7e8892']*(len(labs)-1)+['#196b77'],width=.62)
 ax.set_ylim(0,100);ax.bar_label(bars,fmt='%.2f',padding=2);ax.set_title(title,fontsize=11);ax.tick_params(axis='x',labelsize=8);ax.spines[['top','right']].set_visible(False)
axs[0].set_ylabel('Exact token matches (%)');fig.tight_layout();fig.savefig(o/'accuracy.png',dpi=220);plt.close()
vq=load(VQVAE,'vqvae64.pt')
def show(z):
 a=vq.decode_ids(torch.tensor(z,device=device).reshape(-1,8,8))
 return ((a+1)*127.5).clamp(0,255).byte().permute(0,2,3,1).cpu().numpy()[:,:,:,::-1].copy()
names=json.load(open('ucf128_info.json'))['class_names']
w=ff.write_frames(str(o/'examples.mp4'),(720,308),fps=4,pix_fmt_in='bgr24',codec='libx264',quality=9,macro_block_size=1);w.send(None)
rows=[]
for j in [30,26,37,5]:
 a=ref[ch[j]]
 clips=[show(t) for t in [a,a[4*((np.arange(13)+1)//4)],dense[j]]]
 for i in range(13):
  f=np.full((308,720,3),29,np.uint8)
  for n,lab in enumerate(['VQ reference','Nearest anchor','One decoder']):
   f[34:274,240*n:240*n+240]=cv.resize(clips[n][i],(240,240),interpolation=cv.INTER_CUBIC)
   cv.putText(f,lab,(240*n+12,23),0,.59,(242,242,242),1,cv.LINE_AA)
  cv.putText(f,names[j]+'   /   '+str(i+1)+' of 13     '+('Supplied anchor' if i%4==0 else 'Hidden frame'),(12,297),0,.61,(140,215,245),1,cv.LINE_AA)
  w.send(f.tobytes())
  if i==6:rows.append(cv.resize(f,(480,206)))
w.close()
cv.imwrite(str(o/'check.png'),np.vstack(rows))
