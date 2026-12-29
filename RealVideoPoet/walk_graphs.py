from walk_review import *
import matplotlib.pyplot as plt,csv
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9aa4aa','font.family':'DejaVu Sans'})
def save(fig,name):
 fig.tight_layout();fig.savefig(o/(name+'.png'),dpi=225);fig.savefig(o/(name+'_view.png'),dpi=106);plt.close(fig)
a=np.load('DirectStudy/compare.npz')
fig,ax=plt.subplots(figsize=(6.6,3.25))
scores=np.array([(a[n]==a['truth']).mean((1,2))*100 for n in ['old','near','new']])
bars=ax.barh(['Recursive decoder','Nearest frame','Direct decoder'],scores.mean(1),color=['#a76645','#87939f','#17645e'],height=.56)
ax.bar_label(bars,fmt='%.2f%%',padding=5);ax.invert_yaxis();ax.set(xlim=(0,54),xlabel='Exact token matches (%)');ax.set_title('Nine missing frames per clip  ·  54 UCF101 clips',loc='left',pad=12)
save(fig,'01_Token_accuracy')
ids=[i for i in range(61) if i%4]
def grayhalf(a):return cv.resize(gray(a),(640,360),interpolation=cv.INTER_AREA)
metrics=[]
for path in ['DirectStudy/TokenDetail.mp4','DirectStudy/Hybrid.mp4','DirectStudy/Flow.mp4','WalkReview/Refined.mp4','WalkReview/Multi.mp4']:
 pred=read(path)
 metrics.append([[cv.PSNR(pred[i],frames[i]),structural_similarity(grayhalf(pred[i]),grayhalf(frames[i]),data_range=255)] for i in ids])
m=np.array(metrics)
print(m.mean(1),flush=True)
labels=['Token blend','Hybrid','Previous flow','Full resolution','Multi-scale']
with open(o/'measurements.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['method','frame','PSNR_dB','SSIM'])
 for name,values in zip(labels,m):
  for i,v in zip(ids,values):w.writerow([name,i,*v])
for j,(title,unit) in enumerate([('02_PSNR','PSNR (dB)'),('03_SSIM','SSIM')]):
 fig,ax=plt.subplots(figsize=(6.6,3.45))
 bars=ax.barh(labels,m.mean(1)[:,j],color=['#a7adb5','#6d849a','#416382','#b6633d','#167363'],height=.56)
 ax.bar_label(bars,fmt='%.2f' if not j else '%.4f',padding=5);ax.invert_yaxis();ax.set_xlim(0,27 if not j else 1);ax.set_xlabel(unit);ax.set_title('Kobe Walk  ·  45 hidden frames after MP4 export',loc='left',pad=12)
 save(fig,title)
fig,ax=plt.subplots(figsize=(7,3.45))
for i,color in [(2,'#b6633d'),(4,'#17645e')]:ax.plot(ids,m[i,:,1],marker='o',ms=3,color=color,label=labels[i])
ax.set(xlabel='Hidden frame index',ylabel='SSIM');ax.legend(ncol=2,frameon=False,loc='upper center',bbox_to_anchor=(.5,1.18));ax.grid(axis='y',alpha=.22)
save(fig,'04_Timeline')
worst=ids[m[4,:,1].argmin()];print(worst,(m[4,:,1]>m[2,:,1]).sum())
old=read('DirectStudy/Flow.mp4')
cv.imwrite(str(o/'worst.jpg'),np.hstack([cv.resize(f[0:360,240:610],(296,288)) for f in [frames[worst],old[worst],pred[worst]]]))
