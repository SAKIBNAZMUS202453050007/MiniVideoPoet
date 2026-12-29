"""Score Wan's studio shot using the trio's last eight beats, with small independent onset corrections."""
from pathlib import Path
import numpy as np, cv2 as cv,sys,subprocess,json
sys.path.insert(0,'vendor')
import imageio_ffmpeg as ff
exe=ff.get_ffmpeg_exe()
root=Path('Kaggle_output')
path=root/'Trio.mp4'
regions={'piano':(186,438,379,577),'bow':(450,158,722,403),'guitar':(826,365,1005,530)}
def inspect(path):
    cap=cv.VideoCapture(str(path))
    fps=cap.get(5); frames=[]
    while True:
        ok,f=cap.read()
        if not ok:break
        assert f.shape==(720,1280,3)
        frames.append(f)
    cap.release()
    assert len(frames)==61 and fps==15
    show=[0,10,20,30,40,50,60]
    cv.imwrite('trio_review.jpg',np.vstack([cv.resize(frames[i],(384,216),interpolation=cv.INTER_AREA) for i in show]))
    cv.imwrite('trio_detail.jpg',np.vstack([np.hstack([cv.resize(frames[i][y:Y,x:X],(254,195)) for x,y,X,Y in regions.values()]) for i in show]))
    measures={}
    for label,(x,y,X,Y) in regions.items():
        prev=None;activity=[]
        for f in frames:
            gray=cv.cvtColor(f[y:Y,x:X],cv.COLOR_BGR2GRAY)
            if prev is not None:
                flow=cv.calcOpticalFlowFarneback(prev,gray,None,.5,3,19,3,5,1.1,0)
                activity.append(float(np.percentile(np.linalg.norm(flow,axis=2),88)))
            prev=gray
        measures[label]=np.array(activity)
    return frames,measures
def sound(j,k):
    note='CEGA'[k]+str([4,5,3][j])
    f=Path('Duet/notes')/(['piano','violin','guitar-acoustic'][j]+note+'.mp3')
    a=np.frombuffer(subprocess.check_output([exe,'-loglevel','error','-i',str(f),'-ac','1','-ar','24000','-f','f32le','-']),'<f4')
    a=a[np.where(abs(a)>.035*abs(a).max())[0][0]:]
    a=np.pad(a,(0,24000))[:22000]
    a*=np.minimum(np.arange(len(a))/120,1)*np.linspace(1,0,len(a))**[1.3,1,2][j]
    return a/a[:12000].std()*[.059,.065,.044][j]
if __name__=='__main__':
    frames,motion=inspect(path)
    print({k:round(np.mean(v),2) for k,v in motion.items()})
    seq=[[2,3,2],[1,2,1],[0,1,2],[2,0,1],[3,1,3],[2,2,2],[1,1,2],[0,0,0]]
    mix=np.zeros(120000);cues=[]
    for j,(label,energy) in enumerate(motion.items()):
        times=(np.arange(60)+.5)/15
        for i,row in enumerate(seq):
            target=i*.5+(.25 if j==2 else 0)
            use=np.abs(times-target)<=.105
            peak=np.argmax(np.where(use,energy,-1))
            shift=0 if target==0 else np.clip((times[peak]-target)*.7,-.065,.065)
            onset=round((target+shift)*24000)
            mix[onset:onset+22000]+=sound(j,row[j])
            cues.append([label,int(i),round(onset/24000,4)])
    mix=mix[:96000];mix[-3600:]*=np.linspace(1,0,3600);mix*=.8/max(abs(mix))
    out=root/'Studio_Trio.mp4'
    subprocess.run([exe,'-loglevel','error','-y','-i',str(path),'-f','f32le','-ar','24000','-ac','1','-i','-','-map','0:v:0','-map','1:a:0','-t','4','-c:v','copy','-c:a','aac','-b:a','144k','-movflags','+faststart',str(out)],input=mix.astype('<f4').tobytes(),check=True)
    a=np.frombuffer(subprocess.check_output([exe,'-loglevel','error','-i',str(out),'-map','0:a','-f','f32le','-']),'<f4')
    v=cv.VideoCapture(str(out));n=0
    while v.read()[0]:n+=1
    print(n,v.get(5),len(a)/24000,a.std(),abs(a).max())
    assert n==60 and v.get(5)==15 and .01<a.std()<.5 and len(a)>=96000
    cv.imwrite(str(out.with_suffix('.jpg')),frames[20])
    out.with_suffix('.json').write_text(json.dumps(dict(source='Wan 2.2 TI2V 5B image and prompt',music='Recorded instrument samples from github.com/nbrosowsky/tonejs-instruments. Optical flow used for timing, not pitch.',cues=cues),indent=2))
