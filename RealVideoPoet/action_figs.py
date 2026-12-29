from pathlib import Path
import numpy as np,matplotlib.pyplot as plt,csv,json,cv2 as cv
o=Path('ActionHoldout')
d=np.load(o/'test.npz');s=d['seen']
blue='#1f77b4';gray='#747e87'
def make(title,y):
 fig,ax=plt.subplots(figsize=(9.6,5.4))
 fig.subplots_adjust(left=.13,right=.97,bottom=.19,top=.83)
 ax.spines[['right','top']].set_visible(False);ax.set_title(title,loc='left',pad=14,fontsize=16);ax.set_ylabel(y,fontsize=12)
 ax.set_axisbelow(True);ax.grid(axis='y',alpha=.2);ax.tick_params(labelsize=11)
 return fig,ax
def save(n):
 fig.savefig(o/(n+'.png'),dpi=400);fig.savefig(o/(n+'_small.png'),dpi=80);plt.close(fig)
def vals(k):return [100*d[k][mask,0].mean() for mask in [s,~s]]
def grouped(labels,arr,title,ylab,n,legend):
 global fig,ax
 fig,ax=make(title,ylab)
 for i,(v,c,l) in enumerate(zip(np.array(arr).T,[blue,gray],legend)):
  bars=ax.bar(np.arange(len(labels))+(i-.5)*.35,v,width=.34,color=c,label=l)
  ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=11)
 ax.set_xticks(range(len(labels)),labels);ax.set_ylim(0,np.max(arr)*1.28);ax.legend(loc='upper right',ncol=2,frameon=False);save(n)
fig,ax=make('Held-out UCF101 clips by training exposure','Exact token matches (%)')
bars=ax.bar(['45 seen actions\n1,571 clips','9 unseen actions\n335 clips'],vals('100'),color=blue,width=.46);ax.bar_label(bars,fmt='%.2f%%',padding=5);ax.set_ylim(0,40);save('01_Exposure')
fig,ax=make('Prompt alignment across three sampling seeds','Mean CLIP cosine similarity')
clip=np.load(o/'clip.npy');z=clip.mean(0)
for i,(col,lab) in enumerate([(blue,'Matched'),(gray,'Rotated')]):
 xx=np.arange(3)+(i-.5)*.12
 ax.errorbar(xx,z[:,i],yerr=clip[:,:,i].std(0,ddof=1),marker='o',linestyle='',color=col,capsize=5,label=lab)
ax.set_xticks(range(3),['Seen actions','Unseen actions','New phrasing']);ax.set_xlim(-.45,2.45);ax.legend(frameon=False,ncol=2,loc='upper right');ax.margins(y=.28);save('02_CLIP')
fig,ax=make('Frozen decoder across successive tasks','Right-half exact token matches (%)')
a=np.load(o/'stages.npy').mean((0,2))*100
bars=ax.bar(['Image to video\nFrames 2–4','Continuation\nFrames 5–8','Continuation\nFrames 9–12','Inpainting\nFrames 9–12'],a,width=.56,color=blue)
ax.bar_label(bars,fmt='%.2f%%',padding=4);ax.set_ylim(0,30);save('03_Chain')
grouped(['25% (997)','50% (1,994)','100% (3,988)'],[vals(k) for k in ['25','50','100']],'Training data at a fixed 2,000 updates','Exact token matches (%)','04_Size',['Seen','Unseen'])
grouped(['Original prompt','Rotated prompt','Zero embedding'],[vals(k) for k in ['100','rotated','zero']],'Text conditioning at inference','Exact token matches (%)','05_Ablation',['Seen','Unseen'])
print(a,z)
for j in ['25','50']:print(j,sum(r['partition']=='train' for r in csv.DictReader(open(o/j/'split.csv'))))
for name in ['UnseenActions','NewPrompts']:
 cap=cv.VideoCapture(str(o/(name+'.mp4')));print(name,cap.get(3),cap.get(4),sum(cap.grab() for _ in range(13)))
