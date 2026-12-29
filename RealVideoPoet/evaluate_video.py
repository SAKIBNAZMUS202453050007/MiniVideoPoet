from generate import *
from torchvision.models.video import r3d_18, R3D_18_Weights
net=r3d_18()
path=Path.home()/'Desktop/VideoPoet_Lite/data/r3d_18-b3b3357e.pth'
net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True) if path.exists() else R3D_18_Weights.DEFAULT.get_state_dict(progress=True))
net.fc=torch.nn.Identity()
net.eval().to(device)
@torch.no_grad()
def features(x):
    clips=torch.as_tensor(x).permute(0,1,4,2,3)
    return torch.cat([net(R3D_18_Weights.DEFAULT.transforms()(batch).to(device)).double().cpu() for batch in clips.split(4)])
def distance(x,y):
    a=x-x.mean(0)
    b=y-y.mean(0)
    return float((x.mean(0)-y.mean(0)).square().sum()+(a.square().sum()+b.square().sum()-2*torch.linalg.svdvals(a@b.T).sum())/(len(x)-1))
d=np.load('codes64.npz')
ids=[np.flatnonzero((d['labels']==i)&~d['split'])[0] for i in range(54)]
raw=path.parent/'ucf128.npy'
if raw.exists():
    real=np.load(raw,mmap_mode='r')[ids,:12]
    np.savez_compressed('real_eval.npz',frames=real,ids=ids)
else: real=np.load('real_eval.npz')['frames']
ref=features(real)
motion=lambda x:float(np.abs(np.diff(x.astype(np.float32),axis=1)).mean())
report=dict(real_motion=motion(real),n=54)
for k in KINDS:
    target=Path(k+'_eval.npz')
    if not target.exists() or target.stat().st_mtime < Path(k+'.pt').stat().st_mtime:
        clips=np.concatenate([generate(k,list(range(i,i+18)),seed=37+i) for i in range(0,54,18)])
        np.savez_compressed(target,frames=clips)
    clips=np.load(target)['frames']
    report[k]=dict(r3d_distance=distance(ref,features(clips)),motion=motion(clips))
    print(k,report[k],flush=True)
    Path('video_metrics.json').write_text(json.dumps(report,indent=2))
