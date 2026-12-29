from generate import *
from avtrain import AV,predict
import cv2,imageio_ffmpeg as ff
from tempfile import TemporaryDirectory
modes=['free','outpaint','style','a2v','v2a','av']
freq=np.array([216,240,270,288,324,360,408,432])
def audio(src,n):
    raw=subprocess.run([ff.get_ffmpeg_exe(),'-v','error','-i',str(src),'-t','2','-ac','1','-ar','12000','-f','f32le','-'],capture_output=True,check=True).stdout
    a=np.frombuffer(raw,dtype='<f4')
    if len(a)<n*2000:raise ValueError('Need at least %.2f seconds of sound'%(n/6))
    return a[:n*2000].reshape(n,-1)
def notes(a):
    f=np.abs(np.fft.rfft(a)).T[1:].argmax(0)*6+6
    return np.abs(f[:,None]-freq).argmin(1)+8
def synth(p):
    t=np.arange(2000)/12000
    return (.14*np.sin(2*np.pi*freq[np.array(p)%8,None]*t)*np.hanning(2000)).astype('<f4')
def mux(frames,a,path):
    with TemporaryDirectory() as folder:
        v=Path(folder)/'v.mp4'
        write(frames,v)
        subprocess.run([ff.get_ffmpeg_exe(),'-v','error','-y','-i',str(v),'-f','f32le','-ar','12000','-ac','1','-i','-','-c:v','copy','-c:a','aac','-shortest',str(path)],input=a.astype('<f4').tobytes(),check=True)
def draw(pos):
    frames=[]
    for i,x in enumerate(pos):
        f=np.full((128,128,3),[12,22,44],np.uint8)
        for j in range(8):
            cv2.line(f,(8+16*j,22),(8+16*j,102),(31,54,76),1)
        cv2.circle(f,(8+int(x)*16,64),7,(76,245,195),-1,cv2.LINE_AA)
        cv2.line(f,(4,118),(4+10*(i+1),118),(255,189,69),2)
        frames.append(f)
    return np.stack(frames)
def positions(fr):
    return np.array([cv2.cvtColor(f,cv2.COLOR_RGB2GRAY).sum(0).argmax()*8//f.shape[1] for f in fr])
@torch.no_grad()
def render(mode,src,path,seed=37,prompt=''):
    if mode=='free':
        write(generate('unconditional',[0],seed=seed)[0],path);return
    if mode in ('style','outpaint'):
        frames=read(src)[:12]
        if len(frames)<4:frames=np.repeat(frames,4,axis=0)[:4]
        if mode=='style':
            palette=cv2.COLORMAP_OCEAN if 'ocean' in prompt.lower() else cv2.COLORMAP_INFERNO
            out=[]
            for f in frames:
                gray=cv2.cvtColor(cv2.resize(f,(128,128)),cv2.COLOR_RGB2GRAY)
                img=cv2.applyColorMap(gray,palette)[:,:,::-1].copy()
                img[cv2.Canny(gray,60,120)>0]=[16,20,32]
                out.append(img)
            write(out,path)
        else:
            with TemporaryDirectory() as d:
                padded=np.zeros((4,128,128,3),np.uint8)
                for i,f in enumerate(frames[-4:]):padded[i,:,:64]=cv2.resize(f,(64,128))
                v=Path(d)/'crop.mp4';write(padded,v)
                out=generate('videopoet',[54],'inpaint',v,seed,prompt=prompt)[0]
                out[:,:,:64]=padded[:,:,:64]
                write(out,path)
        return
    net=load(AV,'av.pt')
    def infer(tag,x,n):
        p=torch.tensor([[tag,*x]],device=device,dtype=torch.long)
        return predict(net,p,n)[0].cpu().numpy()%8
    if mode=='a2v':
        a=audio(src,12);out=draw(infer(16,notes(a),12))
    elif mode=='v2a':
        fr=read(src)[:12]
        out=np.stack([cv2.resize(f,(128,128)) for f in fr[np.arange(12)%len(fr)]])
        a=synth(infer(17,positions(out),12))
    else:
        a=audio(src,4);f=read(src)[:1]
        y=infer(18,[*positions(f),*notes(a)],22).reshape(-1,2)
        out=draw([0,*y[:,0]]);out[0]=cv2.resize(f[0],(128,128))
        a=np.vstack([a,synth(y[:,1])[3:]])
    mux(out,a,path)

if __name__=='__main__':
    p=np.arange(12)%8
    mux(draw(p),synth(p),'examples/tones.mp4')
    for m in modes:
        render(m,'examples/tones.mp4' if m in ('a2v','v2a','av') else 'examples/input.mp4','samples/'+m+'.mp4')
        print(m,flush=True)
