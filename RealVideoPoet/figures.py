import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,json
from pathlib import Path
kinds=['gpt','llama','multimodal','videopoet']
names=['GPT-style','Llama-style','Multimodal','VideoPoet-style']
rows=[json.loads(Path(k+'.json').read_text()) for k in kinds]
v=json.loads(Path('video_metrics.json').read_text())
if __name__=='__main__':
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for ax,x,title in zip(axes,[[r['validation']['ucf']['accuracy']*100 for r in rows],[v[k]['motion'] for k in kinds]],['Correct next tokens (%)','Mean absolute pixel change']):
        b=ax.barh(names,x,color=['#376283','#087665','#376283','#376283'],height=.55)
        ax.bar_label(b,fmt='%.2f',padding=6)
        ax.invert_yaxis()
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(title,loc='left',weight='bold',pad=14)
        ax.set_xlim(0,max(x)*1.22)
    fig.savefig('comparison.png',dpi=145)
    plt.close()
    fig,ax=plt.subplots(figsize=(10,3.6),layout='constrained')
    for n,row in zip(names,rows):
        a=np.array(row['history'])
        ax.plot(a[:,0],a[:,1],label=n,lw=2)
    ax.set(xlabel='Update',ylabel='Batch loss (nats per token)')
    ax.legend(ncol=2,frameon=False)
    ax.spines[['top','right']].set_visible(False)
    fig.savefig('loss.png',dpi=145)
    plt.close()
    fig,axs=plt.subplots(5,6,figsize=(10,6),layout='constrained')
    for row,(k,n) in enumerate(zip(['real']+kinds,['Held out']+names)):
        a=np.load(k+'_eval.npz')['frames'][30]
        for j,f in enumerate([0,2,4,6,8,11]):
            ax=axs[row,j]
            ax.imshow(a[f])
            ax.set_xticks([]);ax.set_yticks([])
            ax.spines[:].set_visible(False)
            if j==0:ax.set_ylabel(n,rotation=0,ha='right',va='center',labelpad=8)
            if row==0:ax.set_title('Frame '+str(f+1))
    fig.savefig('kayaking.png',dpi=115)
