"""Run from RealVideoPoet. Measures the original saved checkpoints without changing them."""
from generate import generate
from model import *
from time import perf_counter
import cv2,platform
from recurrent import Recurrent as Decoder
KINDS=['gru','lstm']
out=Path('SixModels');out.mkdir(exist_ok=True)
def sync():
    if device=='cuda':torch.cuda.synchronize()
@torch.inference_mode()
def measure():
    x,y,train,text=data()
    info={'device':torch.cuda.get_device_name() if device=='cuda' else platform.processor(),'torch':str(torch.__version__),'classes':54}
    clip=json.loads(Path('SixModels/clip_scores.json').read_text())
    video=json.loads(Path('SixModels/video_metrics.json').read_text())
    rows={}
    for k in KINDS:
        net=Decoder(k).to(device).eval()
        mat=torch.zeros(512,512,dtype=torch.long)
        net.load_state_dict(torch.load(k+'.pt',map_location=device,weights_only=True))
        r=rows[k]={}
        for split,sel in [('train',train),('validation',~train)]:
            indices=torch.where(sel & (y!=54))[0];total=0
            for ids in indices.split(32):
                target=x[ids,:4].flatten(1)
                logits=net(F.pad(target[:,:-1],(1,0),value=512),text[y[ids]])
                if split=='validation':mat+=torch.bincount((target*512+logits.argmax(-1)).flatten().cpu(),minlength=512*512).view(512,512)
                total+=F.cross_entropy(logits.transpose(1,2),target,reduction='sum').item()
            r[split]=total/(len(indices)*256)
            info[split+'_clips']=len(indices)
        saved=json.loads(Path(k+'.json').read_text())
        assert abs(r['validation']-saved['validation']['ucf']['nll'])<.001
        np.savetxt(out/(k+'_512.csv'),mat.numpy(),fmt='%d',delimiter=',')
        assert mat.sum()==487936 and abs(float(mat.trace()/mat.sum())-saved['validation']['ucf']['accuracy'])<1e-6
        r.update(times=[],steps=saved['steps'])
        print(k,r,flush=True)
    del net,x,y,train,text
    def run(k,i):
        sync();t=perf_counter()
        arr=generate(k,[30],seed=37+i)
        sync();elapsed=perf_counter()-t
        assert arr.shape==(1,12,128,128,3)
        return elapsed
    for k in KINDS:run(k,0)
    for i in range(1,6):
        for j in range(len(KINDS)):
            k=KINDS[(j+i)%len(KINDS)]
            rows[k]['times'].append(run(k,i))
        print('Timing round',i,flush=True)
    for k in KINDS+['real']:
        r=rows.setdefault(k,{})
        r.update(clip=clip[k]['cosine'],control=clip[k]['rotated'])
        assert abs(np.mean(clip[k]['per_class'])-r['clip'])<1e-5
        if k!='real':r.update(r3d=video[k]['r3d_distance'],median=float(np.median(r['times'])))
        a=np.load(k+'_eval.npz')['frames']
        assert a.shape==(54,12,128,128,3)
        r['motion']=float(np.abs(np.diff(a.astype(np.float32),axis=1)).mean())
        assert abs(r['motion']-(video['real_motion'] if k=='real' else video[k]['motion']))<.001
        gray=np.stack([cv2.cvtColor(f,cv2.COLOR_RGB2GRAY) for f in a.reshape(-1,128,128,3)]).reshape(54,12,128,128).astype(np.float32)
        def blur(z):return np.stack([cv2.GaussianBlur(f,(11,11),1.5) for f in z.reshape(-1,128,128)]).reshape(z.shape)[:,:,5:-5,5:-5]
        m=blur(gray);var=blur(gray**2)-m*m
        u,v=m[:,:-1],m[:,1:]
        cov=blur(gray[:,:-1]*gray[:,1:])-u*v
        s=(2*u*v+6.5025)*(2*cov+58.5225)/((u*u+v*v+6.5025)*(var[:,:-1]+var[:,1:]+58.5225))
        r['ssim']=float(s.mean());r['clip_ssim']=s.mean(axis=(1,2,3)).tolist()
        print(k,r['ssim'],r.get('median'),flush=True)
    (out/'results.json').write_text(json.dumps(dict(info=info,rows=rows),indent=2))
if __name__=='__main__':measure()

