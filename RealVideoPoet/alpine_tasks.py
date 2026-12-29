from predict_motion import getnet,forecast,save,ff
from pathlib import Path
import numpy as np,cv2 as cv,json,subprocess
from PIL import Image,ImageDraw,ImageFont
from tempfile import TemporaryDirectory
root=Path('Kaggle_output')
def read(p):
    v=cv.VideoCapture(str(p));a=[]
    while True:
        ok,f=v.read()
        if not ok:break
        a.append(f)
    v.release()
    return a
def score(a,b):
    return float(10*np.log10(255**2/max(1e-10,np.mean((a.astype(float)-b)**2))))
def strip(name,images,labels):
    w=480;h=270
    im=Image.new('RGB',(w*len(images),h+44),'#142e43')
    d=ImageDraw.Draw(im);font=ImageFont.truetype('C:/Windows/Fonts/calibrib.ttf',23)
    for j,(f,t) in enumerate(zip(images,labels)):
        im.paste(Image.fromarray(f[:,:,::-1]).resize((w,h),Image.Resampling.LANCZOS),(j*w,0))
        d.text((j*w+15,h+6),t,font=font,fill='white')
    im.save(root/(name+'.jpg'),quality=96)
if __name__=='__main__':
    frames=read(root/'Alpine.mp4');assert len(frames)==61
    stats={}
    mask=np.zeros((720,1280),np.uint8);mask[252:352,460:590]=255
    missing=mask>0
    damaged=[];repaired=[];bench=[]
    for i,f in enumerate(frames):
        if i%2==1:
            bad=f.copy();bad[missing]=0
            spatial=cv.inpaint(bad,mask,4,cv.INPAINT_TELEA)
            out=bad.copy()
            out[missing]=cv.addWeighted(frames[i-1],.5,frames[i+1],.5,0)[missing]
            bench.append([score(f[missing],v[missing]) for v in (bad,spatial,out)])
            assert np.array_equal(f[~missing],out[~missing])
        else:bad=out=f
        damaged.append(bad);repaired.append(out)
    stats['masked_psnr_black_telea_temporal']=np.mean(bench,axis=0).tolist()
    save(repaired,root/'Restored.mp4',12)
    strip('Repair',[x[168:438,316:796] for x in (damaged[23],repaired[23],frames[23])],['Masked input','Temporal repair','Original crop'])
    net=getnet()
    held=forecast(net,*frames[54:56],5)
    stats['heldout_psnr_static_neural']=[np.mean([score(a,b) for a,b in zip(seq,frames[56:])]) for seq in ([frames[55]]*5,held)]
    pred=forecast(net,*frames[-2:],5)
    save(frames+pred,root/'Extended.mp4',12)
    strip('Forecast',[frames[55],held[-1],frames[-1]],['Last input · frame 56','Prediction · frame 61','Actual · frame 61'])
    # Motion-driven Foley. Detect changes in the lower part of the horse.
    mono=[cv.cvtColor(f[380:610,175:940],cv.COLOR_BGR2GRAY) for f in frames]
    energy=np.array([0]+[cv.absdiff(a,b).mean() for a,b in zip(mono,mono[1:])])
    peaks=[]
    for i in np.argsort(-energy):
        if 0<i<60 and energy[i]>=np.percentile(energy,60) and all(abs(i-j)>=4 for j in peaks):peaks.append(int(i))
    hz=24000;rng=np.random.default_rng(7)
    sound=np.zeros(61*hz//12)
    t=np.arange(int(.2*hz))/hz
    for i in sorted(peaks):
        j=i*hz//12
        pulse=np.sin(2*np.pi*(116*t-130*t*t))*np.exp(-24*t)+.48*rng.normal(size=len(t))*np.exp(-78*t)
        sound[j:j+len(t)]+=pulse[:len(sound)-j]*(energy[i]/max(energy))
    sound=.75*sound/max(abs(sound))
    stats['motion_cues_seconds']=[round(i/12,3) for i in sorted(peaks)]
    subprocess.run([ff.get_ffmpeg_exe(),'-loglevel','error','-y','-i',str(root/'Alpine.mp4'),'-f','f32le','-ar',str(hz),'-ac','1','-i','-','-map','0:v','-map','1:a','-c:v','copy','-c:a','aac',str(root/'Foley.mp4')],input=sound.astype('<f4').tobytes(),check=True)
    a=np.frombuffer(subprocess.check_output([ff.get_ffmpeg_exe(),'-loglevel','error','-i',str(root/'Foley.mp4'),'-map','0:a','-f','f32le','-']),dtype='<f4')
    assert np.isfinite(a).all() and a.std()>.01 and len(a)>=len(sound)
    chart=Image.new('RGB',(1440,260),'#f0f5fa')
    d=ImageDraw.Draw(chart)
    for j in range(1440):
        y=int(104*max(abs(a[j*84:(j+1)*84])))
        d.line((j,111-y,j,111+y),fill='#147383')
    for i in peaks:
        j=int(i*1440/61);d.line((j,8,j,211),fill='#d17537',width=3)
    for i in range(6):d.text((i*279+4,218),str(i)+' s',font=ImageFont.truetype('C:/Windows/Fonts/calibrib.ttf',24),fill='#142e43')
    chart.save(root/'Audio.png')
    for n,count in [('Extended',66),('Restored',61),('Foley',61)]:
        assert len(read(root/(n+'.mp4')))==count
    for k in ['gpt','llama','multimodal','videopoet']:
        r=json.load(open(k+'.json'));assert r['steps']==1500 and Path(k+'.pt').exists()
        stats[k]=[r['validation']['ucf']['accuracy'],json.load(open('video_metrics.json'))[k]['r3d_distance'],json.load(open('clip_scores.json'))[k]['cosine']]
    print(stats)
    Path('alpine_metrics.json').write_text(json.dumps(stats,indent=2))
