"""Plain matplotlib plots from measurement logs. No synthetic observations."""
from pathlib import Path
import json,csv,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
p=Path('Model_Graphs')
r=json.loads((p/'results.json').read_text())['rows']
keys=['gpt','llama','multimodal','videopoet']
names=['GPT-style','Llama-style','Multimodal','VideoPoet-style']
colors=['#3274a1','#e1812c','#3a923a','#c03d3e']
if Path('clip_scores.json').exists():
    cls=json.loads(Path('clip_scores.json').read_text())
    hist={k:json.loads(Path(k+'.json').read_text())['history'] for k in keys}
    (p/'observations.json').write_text(json.dumps(dict(hist=hist,clip={k:v['per_class'] for k,v in cls.items()})))
d=json.loads((p/'observations.json').read_text())
plt.style.use('default')
plt.rcParams.update({'font.size':10,'axes.titlesize':12,'axes.labelsize':10,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'pdf.fonttype':42})
x=np.arange(4)
def vals(k):return [r[m][k] for m in keys]
def axes(ax,title,unit,extra=False):
    ax.set_title(title,pad=10)
    ax.set_ylabel(unit)
    ax.set_xticks(np.arange(4+int(extra)),names+(['Real clips'] if extra else []),fontsize=9)
    ax.grid(axis='y',color='.88',lw=.65)
def loss(fig):
    a,b=fig.subplots(1,2,gridspec_kw={'width_ratios':[1.1,1]})
    for k,n,c in zip(keys,names,colors):
        steps,l=np.array(d['hist'][k]).T
        a.plot(steps,l,'.-',label=n,color=c,lw=1.5,ms=6)
    a.set(xlabel='Training step',ylabel='Batch loss (nats/token)',title='Training loss')
    a.grid(alpha=.25);a.legend(fontsize=8,frameon=False)
    axes(b,'Train vs validation at step 1,500','Mean NLL (nats/token)')
    for j,key in enumerate(['train','validation']):
        bars=b.bar(x+(j-.5)*.38,vals(key),.38,label=['Train','Validation'][j],color=colors[j])
        b.bar_label(bars,fmt='%.2f',fontsize=8,padding=3)
    b.tick_params(axis='x',labelrotation=15)
    b.legend(ncol=2,frameon=False,loc='upper right',fontsize=9);b.set_ylim(0,5.85)
    b.set_xlabel('UCF subset, first four frames per clip')
def dist(fig,clip):
    a=fig.subplots()
    axes(a,'CLIP scores by model' if clip else 'Temporal consistency by model','Image–text cosine similarity' if clip else 'Mean adjacent-frame SSIM',True)
    for i,(k,c) in enumerate(zip(keys+['real'],colors+['#777777'])):
        y=np.array(d['clip'][k] if clip else r[k]['clip_ssim'])
        assert len(y)==54
        a.boxplot(y,positions=[i],widths=.45,manage_ticks=False,patch_artist=True,showfliers=False,boxprops={'facecolor':c+'26','edgecolor':c},medianprops={'color':'k','linewidth':1.5},whiskerprops={'color':c},capprops={'color':c})
        a.scatter(i+.31+.09*np.sin(np.arange(54)*2.4),y,s=10,color=c,alpha=.65,edgecolors='none')
    a.set_xlim(-.55,4.65)
    a.set_xlabel('Each point represents one clip (54 per group). Box lines show medians.',labelpad=10)
def quality(fig):
    a=fig.subplots()
    axes(a,'Generated vs real video features','Fréchet distance (R3D-18)')
    bars=a.bar(x,vals('r3d'),.57,color=colors)
    a.bar_label(bars,padding=4,fmt='%.2f')
    a.set_ylim(0,280);a.set_xlabel('54 clips per set (lower is better)',labelpad=9)
def speed(fig):
    a=fig.subplots()
    axes(a,'Inference time per clip','Time (seconds)')
    for i,(ts,c) in enumerate(zip(vals('times'),colors)):
        m=np.median(ts)
        a.scatter(i+np.linspace(-.15,.15,5),ts,s=35,color=c,zorder=3)
        a.hlines(m,i-.23,i+.23,color='black',lw=1.3)
        a.text(i,max(ts)+.07,f'{m:.3f} s',ha='center',fontsize=9)
    a.set_ylim(1.8,3.48);a.set_xlim(-.55,3.55)
    a.set_xlabel('RTX 3050 Laptop GPU, 12 frames at 128 × 128. Black lines show medians of five runs.',fontsize=9,labelpad=10)
with PdfPages(p/'Model_Comparisons.pdf') as pdf:
    for i,(slug,fn) in enumerate([('loss',loss),('clip',lambda f:dist(f,True)),('temporal',lambda f:dist(f,False)),('quality',quality),('time',speed)],1):
        fig=plt.figure(figsize=(11 if i==1 else 7.6,4.5),layout='constrained')
        fn(fig);pdf.savefig(fig);fig.savefig(p/f'{i:02}_{slug}.png',dpi=220);plt.close(fig)
for src in ['measure_models.py','plot_models.py']:shutil.copy(src,p)
shutil.make_archive('Model_Graphs','zip',p)
