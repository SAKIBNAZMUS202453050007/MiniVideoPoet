from pathlib import Path
import sys,subprocess,numpy as np,cv2 as cv,itertools,json,wave
sys.path.insert(0,'vendor')
import imageio_ffmpeg as ff
exe=ff.get_ffmpeg_exe()
p=Path('Duet');sr=24000;step=12000;fps=24
inst=['piano','violin','guitar-acoustic'];octaves=[4,5,3];colors=[(245,203,126),(94,186,255),(154,225,142)]
def sample(j,n):
    path=p/'notes'/(inst[j]+n+str(octaves[j])+'.mp3')
    a=np.frombuffer(subprocess.check_output([exe,'-v','error','-i',str(path),'-ar',str(sr),'-ac','1','-f','f32le','-']),'<f4')
    a=a[np.where(abs(a)>.035*abs(a).max())[0][0]:]
    a=np.pad(a,(0,24000))[:22000]
    a*=np.minimum(np.arange(len(a))/120,1)*np.linspace(1,0,len(a))**[1.3,1,2][j]
    return a/a[:step].std()*[.059,.065,.044][j]
bank=np.array([[sample(j,n) for n in 'CEGA'] for j in range(3)])
def mix(seq):
    a=np.zeros(len(seq)*step+24000)
    for i,row in enumerate(seq):
        for j,k in enumerate(row):
            start=i*step+(6000 if j==2 else 0)
            a[start:start+22000]+=bank[j,k]
    a=a[:len(seq)*step];a[-3000:]*=np.linspace(1,0,3000)
    return a.astype('<f4')
def hear(a,n):
    choices=np.array(list(itertools.product(range(4),repeat=n)))
    templates=np.stack([mix([q])[:9600] for q in choices])
    snd=a.reshape(-1,step)[:,:9600]
    return choices[((snd[:,None,:]-templates)**2).mean(2).argmin(1)]
def see(path,n):
    v=cv.VideoCapture(str(path));seq=[]
    for i in range(int(v.get(7))):
        ok,f=v.read();assert ok
        if i%12==5:
            seq.append([np.argmax([f[505+j*62:530+j*62,271+k*64:296+k*64].mean() for k in range(4)]) for j in range(n)])
    return np.array(seq)
base=cv.resize(cv.imread(str(p/'cover.png')),(1280,720),interpolation=cv.INTER_AREA)
base[410:]=(base[410:]*np.linspace(1,.15,310)[:,None,None]).astype('uint8')
def render(name,a,seq,video=None):
    dest=p/(name+'.mp4')
    if video is None:
        video=p/'muted.mp4'
        w=ff.write_frames(str(video),(1280,720),fps=fps,pix_fmt_in='bgr24',codec='libx264',quality=9,macro_block_size=1,ffmpeg_log_level='error');w.send(None)
        for t in range(12*len(seq)):
            f=base.copy()
            for j,k in enumerate(seq[t//12]):
                y=517+62*j;c=colors[j]
                cv.putText(f,['PIANO','VIOLIN','GUITAR'][j],(60,y+7),0,.7,c,2,cv.LINE_AA)
                for q in range(4):
                    x=283+64*q
                    cv.circle(f,(x,y),17,c if k==q else (48,43,39),-1,cv.LINE_AA)
                    cv.putText(f,'CEGA'[q],(x-6,y+6),0,.51,(20,20,20) if k==q else (228,228,228),1,cv.LINE_AA)
                    if k==q:cv.circle(f,(x,y),5,c,-1)
                for i,row in enumerate(seq):
                    x=550+int(640*i/len(seq));h=y+14-int(row[j])*10
                    cv.line(f,(x,h),(x+int(640/len(seq))-5,h),c if i<=t//12 else tuple(int(u*.4) for u in c),6,cv.LINE_AA)
            x=550+int(640*t/(12*len(seq)))
            cv.line(f,(x,482),(x,490+62*len(seq)),(230,240,255),2)
            for i,val in enumerate(a[t*1000:(t+1)*1000].reshape(100,10).std(1)):
                x=62+11*i;cv.line(f,(x,689),(x,689-min(24,int(100*val))),(185,210,225),3)
            if t==42:cv.imwrite(str(p/(name+'.jpg')),f)
            w.send(f.tobytes())
        w.close()
    subprocess.run([exe,'-loglevel','error','-y','-i',str(video),'-f','f32le','-ar',str(sr),'-ac','1','-i','-','-map','0:v','-map','1:a','-c:v','copy','-c:a','aac','-b:a','160k',str(dest)],input=a.tobytes(),check=True)
    raw=np.frombuffer(subprocess.check_output([exe,'-loglevel','error','-i',str(dest),'-map','0:a','-f','f32le','-']),'<f4')
    assert np.max(abs(raw))<1.01 and len(raw)>=len(a)
    print(name,round(float(np.max(abs(raw))),3),float((see(dest,seq.shape[1])==seq).mean()),flush=True)
    return dest
seq=np.array([[0,1,0],[1,2,2],[2,3,0],[1,2,2],[3,1,3],[1,0,1],[0,1,3],[1,2,1],[2,3,2],[1,2,1],[0,1,2],[2,0,1],[3,1,3],[2,2,2],[1,1,2],[0,0,0]])
for n in [2,3]:
    a=mix(seq[:,:n])
    with wave.open(str(p/('input%d.wav'%n)),'wb') as w:
        w.setparams((1,2,sr,len(a),'NONE',''));w.writeframes((a*32767).astype('<i2').tobytes())
    pred=hear(a,n)
    first=render('Duet' if n==2 else 'Audio_to_video',a,pred)
    print('input notes matched',np.mean(pred==seq[:,:n]))
observed=see(first,3);assert np.array_equal(observed,seq)
render('Video_to_audio',mix(observed),observed,first)
motif=hear(a[:4*step],3)
motif[0]=observed[0]
future=np.vstack([motif,motif[::-1],np.roll(motif,1,axis=0),motif[::-1]])
future[-1]=0
render('AV_continuation',np.r_[a[:4*step],mix(future)[4*step:]],future)
(p/'muted.mp4').unlink()

