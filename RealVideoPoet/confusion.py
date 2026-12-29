from model import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv,zipfile
p=Path('Confusion_Matrices');p.mkdir(exist_ok=True)
x,y,train,text=data()
ix=torch.where((~train)&(y!=54))[0]
target=x[ix,:4].flatten(1)
top=torch.bincount(target.flatten(),minlength=512).topk(12).indices.cpu().numpy()
mapping=np.full(512,12);mapping[top]=np.arange(12)
classes=list(map(str,top))+['Other']
names=['GPT-style','Llama-style','Multimodal','VideoPoet-style']
summary=[]
with torch.inference_mode():
 for k,name in zip(KINDS,names):
    m=Decoder(k).to(device).eval()
    m.load_state_dict(torch.load(k+'.pt',map_location=device,weights_only=True))
    counts=np.zeros((512,512),dtype=np.int64)
    for ids in ix.split(32):
        truth=x[ids,:4].flatten(1)
        pred=m(F.pad(truth[:,:-1],(1,0),value=512),text[y[ids]]).argmax(-1)
        counts+=np.bincount((truth*512+pred).flatten().cpu().numpy(),minlength=512**2).reshape(512,512)
    accuracy=counts.trace()/counts.sum()
    assert counts.sum()==1906*256 and abs(accuracy-json.loads(Path(k+'.json').read_text())['validation']['ucf']['accuracy'])<1e-6
    print(k,counts.sum(),accuracy,flush=True)
    summary.append([name,len(ix),counts.sum(),counts.trace(),accuracy])
    with (p/(k+'_512.csv')).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['actual / predicted',*range(512)])
        for i,row in enumerate(counts):w.writerow([i,*row])
    cm=np.zeros((13,13),dtype=np.int64)
    np.add.at(cm,(mapping[:,None],mapping[None,:]),counts)
    pct=100*cm/cm.sum(1,keepdims=True)
    fig,ax=plt.subplots(figsize=(9.4,8.3),layout='constrained')
    im=ax.imshow(pct,cmap='Blues',vmin=0,vmax=100)
    ax.set_xticks(range(13),classes);ax.set_yticks(range(13),classes)
    ax.set_xlabel('Predicted visual token',labelpad=9);ax.set_ylabel('Actual visual token',labelpad=9)
    ax.set_title(f'{name} confusion matrix\nUCF validation set  |  Full token accuracy {accuracy:.2%}',pad=14)
    for i,j in np.ndindex(pct.shape):
        a=pct[i,j]
        ax.text(j,i,('0' if not cm[i,j] else '<0.1' if a<.05 else f'{a:.1f}'),ha='center',va='center',color='white' if a>53 else '#182535',fontsize=8.5)
    fig.colorbar(im,ax=ax,shrink=.85,label='Percentage of each row')
    ax.set_xlabel('Predicted visual token\n\n12 most frequent target tokens shown. Other groups the remaining 500 tokens.\nThe Other–Other cell includes mismatches within that group.',fontsize=10)
    fig.savefig(p/(k+'.png'),dpi=300)
    if k=='gpt':fig.savefig('cm_check.png',dpi=70)
    plt.close(fig)
with (p/'accuracy.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['model','clips','tokens','correct','accuracy']);w.writerows(summary)
with zipfile.ZipFile('Confusion_Matrices.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in p.iterdir():z.write(f,f.name)
 z.write('confusion.py')
with zipfile.ZipFile('Confusion_Matrices.zip') as z:assert z.testzip() is None
