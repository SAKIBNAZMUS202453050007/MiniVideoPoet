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
colors=['#2261AA','#CC6812','#087C65','#94478D']
if Path('clip_scores.json').exists():
    cls=json.loads(Path('clip_scores.json').read_text())
    hist={k:json.loads(Path(k+'.json').read_text())['history'] for k in keys}
    (p/'observations.json').write_text(json.dumps(dict(hist=hist,clip={k:v['per_class'] for k,v in cls.items()})))
d=json.loads((p/'observations.json').read_text())
markers=['o','s','^','D','P']
plt.style.use('default')
plt.rcParams.update({'font.size':10,'axes.titlesize':12,'axes.labelsize':10,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'pdf.fonttype':42})
x=np.arange(4)
def vals(k):return [r[m][k] for m in keys]
def axes(ax,title,unit,extra=False):
    ax.set_title(title,pad=10)
    ax.set_ylabel(unit)
    ax.set_xticks(np.arange(4+int(extra)),names+(['Real clips'] if extra else []),fontsize=9)
    ax.grid(axis='y',color='.88',lw=.65)
def training(fig):
    a=fig.subplots()
    for k,n,c in zip(keys,names,colors):
        steps,l=np.array(d['hist'][k]).T
        a.plot(steps,l,marker=markers[names.index(n)],label=n,color=c,lw=1.7,ms=5,mfc='white',mew=1.3)
    a.set(xlabel='Training step',ylabel='Batch loss (nats/token)',title='Training loss')
    a.grid(alpha=.25);a.legend(fontsize=8,frameon=False)
def validation(fig):
    b=fig.subplots()
    axes(b,'Train vs validation at step 1,500','Mean NLL (nats/token)')
    for j,key in enumerate(['train','validation']):
        bars=b.bar(x+(j-.5)*.38,vals(key),.36,color=colors,alpha=1 if j else .38,hatch='' if j else '//',edgecolor=colors)
        b.bar_label(bars,fmt='%.2f',fontsize=8,padding=3)
    b.tick_params(axis='x',labelrotation=0)
    from matplotlib.patches import Patch
    b.legend(handles=[Patch(facecolor='.85',hatch='//',label='Training'),Patch(facecolor='.3',label='Validation')],ncol=2,frameon=False,fontsize=9);b.set_ylim(0,5.85)
    b.set_xlabel('UCF subset, first four frames per clip')
def dist(fig,clip):
    a=fig.subplots()
    axes(a,'CLIP scores by model' if clip else 'Temporal consistency by model','Image–text cosine similarity' if clip else 'Mean adjacent-frame SSIM',True)
    for i,(k,c) in enumerate(zip(keys+['real'],colors+['#777777'])):
        y=np.array(d['clip'][k] if clip else r[k]['clip_ssim'])
        assert len(y)==54
        a.boxplot(y,positions=[i],widths=.45,manage_ticks=False,patch_artist=True,showfliers=False,boxprops={'facecolor':c+'26','edgecolor':c},medianprops={'color':'k','linewidth':1.5},whiskerprops={'color':c},capprops={'color':c})
        a.scatter(i+.31+.09*np.sin(np.arange(54)*2.4),y,s=15,marker=markers[i],color=c,alpha=.65,edgecolors='none')
    a.set_xlim(-.55,4.65)
    a.set_xlabel('Each point represents one clip (54 per group). Box lines show medians.',labelpad=10)
def quality(fig):
    a=fig.subplots()
    axes(a,'Generated vs real video features','Fréchet distance (R3D-18)')
    for i,value in enumerate(vals('r3d')):
        a.scatter(i,value,marker=markers[i],s=100,color=colors[i],zorder=3)
        a.text(i,value+.65,f'{value:.2f}',ha='center',color=colors[i],weight='bold')
    a.set_ylim(242,257);a.set_xlim(-.5,3.5);a.set_xlabel('54 generated clips vs 54 real clips (lower is better)',labelpad=9)
def speed(fig):
    a=fig.subplots()
    axes(a,'Inference time per clip','Time (seconds)')
    for i,(ts,c) in enumerate(zip(vals('times'),colors)):
        m=np.median(ts)
        a.scatter(i+np.linspace(-.15,.15,5),ts,marker=markers[i],s=48,color=c,zorder=3)
        a.hlines(m,i-.23,i+.23,color='black',lw=1.3)
        a.text(i,max(ts)+.07,f'{m:.3f} s',ha='center',fontsize=9)
    a.set_ylim(1.8,3.48);a.set_xlim(-.55,3.55)
    a.set_xlabel('RTX 3050 Laptop GPU, 12 frames at 128 × 128. Black lines show medians of five runs.',fontsize=9,labelpad=10)

dest=Path('Research_Figures')
dest.mkdir(exist_ok=True)
for name,fn in [('01_Training_Loss',training),('02_Train_vs_Validation',validation),('03_CLIP_Score',lambda fig:dist(fig,True)),('04_Temporal_Consistency',lambda fig:dist(fig,False)),('05_Video_Quality',quality),('06_Inference_Time',speed)]:
    fig=plt.figure(figsize=(7.6,4.5),layout='constrained')
    fn(fig)
    assert len(fig.axes)==1
    fig.savefig(dest/(name+'.png'),dpi=300)
    plt.close(fig)
import zipfile
from PIL import Image
with zipfile.ZipFile('Research_Figures.zip','w',zipfile.ZIP_DEFLATED) as z:
    for file in sorted(dest.glob('*.png')):
        with Image.open(file) as im:
            print(file.name,im.size)
            im.verify()
        z.write(file,file.name)
with zipfile.ZipFile('Research_Figures.zip') as z:assert len(z.namelist())==6 and z.testzip() is None
