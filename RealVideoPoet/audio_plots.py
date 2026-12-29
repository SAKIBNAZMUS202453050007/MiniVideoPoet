import matplotlib.pyplot as plt,numpy as np,cv2 as cv,sys,subprocess
from pathlib import Path
from PIL import Image
sys.path.insert(0,'vendor')
import imageio_ffmpeg as ff
o=Path('AudioAudit')
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.right':False,'axes.spines.top':False})
models=['gpt','llama','multimodal','videopoet','gru','lstm']
for i,n in enumerate(models):
 a=np.loadtxt((Path('Confusion_Matrices') if i<4 else Path('SixModels'))/(n+'_512.csv'),delimiter=',',skiprows=int(i<4),dtype=int)
 if i<4:a=a[:,1:]
 totals=a.sum(1)
 if i==0:
  counts=totals;top=np.argsort(-counts)[:6]
  S=np.zeros((512,7));S[:,-1]=1;S[top,-1]=0;S[top,np.arange(6)]=1
 assert np.array_equal(totals,counts)
 m=S.T@a@S;m=m*100/m.sum(1,keepdims=True)
 fig,ax=plt.subplots(figsize=(2.77,2.47))
 ax.imshow(m,cmap='Blues',vmin=0,vmax=100)
 labs=[str(k) for k in top]+['Rest']
 ax.set_xticks(range(7),labs);ax.set_yticks(range(7),labs);ax.tick_params(length=0,labelsize=7,pad=3)
 for y,x in np.ndindex(m.shape):
  v=m[y,x];ax.text(x,y,'<1' if 0<v<.5 else str(round(v)),ha='center',va='center',fontsize=7,color='white' if v>55 else '#142b41')
 fig.subplots_adjust(left=.16,right=.97,bottom=.13,top=.98);fig.savefig(o/(n+'.png'),dpi=330);plt.close()
print(top)
r,vis,pre,post=np.load(o/'pitch_sets.npy')
m=r.sum(1)
fig,ax=plt.subplots(figsize=(6,2.55))
vals=[(post[m==i]==r[m==i]).all(1).mean()*100 for i in range(4)]
bars=ax.barh(['Rest','One note','Two notes','Three notes'],vals,height=.56,color=['#6b7c89','#326879','#326879','#ac562d'])
ax.bar_label(bars,labels=[f'{v:.1f}%' for v in vals],padding=4,fontsize=9)
ax.set(xlabel='Frames with the exact pitch set (%)',xlim=(0,116),xticks=range(0,101,20));ax.invert_yaxis()
fig.tight_layout();fig.savefig(o/'Chords.png',dpi=250);plt.close()
src=o/'Test03.mp4'
raw=subprocess.check_output([ff.get_ffmpeg_exe(),'-loglevel','error','-i',str(src),'-map','0:a','-ar','24000','-f','f32le','-'])
audio=np.frombuffer(raw,dtype='<f4')[:176000]
fig,(ax,bx)=plt.subplots(2,1,figsize=(6.15,3.15),sharex=True,gridspec_kw={'height_ratios':[1,2]})
ax.plot(np.arange(0,len(audio),6)/24000,audio[::6],color='#1d6566',lw=.45);ax.set_ylabel('Amplitude')
bx.specgram(audio,Fs=24000,NFFT=2048,noverlap=1800,cmap='magma',vmin=-90,vmax=-30);bx.set(ylim=(0,1250),xlabel='Time (s)',ylabel='Frequency (Hz)')
for i,bad in enumerate((post[318:494]!=r[318:494]).any(1)):
 if bad:ax.axvspan(i/24,(i+1)/24,color='#da8d42',alpha=.36,lw=0)
fig.tight_layout();fig.savefig(o/'Sound.png',dpi=240);plt.close()
for n in ['Sound','Chords','gpt']:
 im=Image.open(o/(n+'.png'));im.thumbnail((455,215));im.save(o/(n+'Check.png'))
