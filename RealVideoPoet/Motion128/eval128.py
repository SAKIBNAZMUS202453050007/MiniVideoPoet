state=torch.load('motion128.pt',map_location=device,weights_only=True)
net.load_state_dict(state['model']);net.eval()
print('Selected step',state['step'])
h=np.array(hist)
for name,cols,labels,ylabel in [('Loss',[1,2],['Training','Validation'],'L1 + gradient loss'),('PSNR',[3,4],['Repeat last frame','Motion128'],'Validation PSNR (dB)')]:
 fig,ax=plt.subplots(figsize=(7,3.5))
 for col,lab,color in zip(cols,labels,['#aa552b','#176075']):ax.plot(h[:,0],h[:,col],label=lab,color=color)
 ax.set(xlabel='Update',ylabel=ylabel);ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(name+'.png',dpi=200);plt.show()
@torch.no_grad()
def rollout(x):
 pair=x[:,:2];out=[]
 for _ in range(10):
  y=net(pair);out.append(y);pair=torch.stack([pair[:,1],y],1)
 return torch.stack(out,1)
with torch.no_grad():
 ref=data[:nv].float()/255
 pred=torch.cat([rollout(x) for x in ref.split(16)])
 repeat=ref[:,1:2].expand_as(pred)
 curves=[(-10*(a-ref[:,2:]).square().mean((2,3,4)).clamp_min(1e-10).log10()).mean(0).cpu().numpy() for a in [repeat,pred]]
 np.savetxt('horizons.csv',np.array(curves).T,delimiter=',',header='repeat,predicted',comments='')
 print('Ten-step PSNR',np.array(curves).mean(1))
 import imageio.v2 as imageio
 frames=[]
 for i in range(min(6,nv)):
  for j in range(10):
   row=torch.cat([ref[i,j+2],repeat[i,j],pred[i,j]],2)
   frames.append(cv.resize((row.permute(1,2,0)*255).byte().cpu().numpy(),(768,256)))
 imageio.mimsave('comparison.mp4',frames,fps=5,codec='libx264')
 cv.imwrite('preview.png',np.vstack(frames[4::10])[:,:,::-1])
print('Reference | Repeat | Forecast')
display(Video('comparison.mp4',embed=True))
