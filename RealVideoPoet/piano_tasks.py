"""Controlled monophonic keyboard experiment, half-second notes, C major."""
from pathlib import Path
import sys,subprocess,tempfile,json,wave
import numpy as np,cv2 as cv
sys.path.insert(0,'vendor')
import imageio_ffmpeg as ff
exe=ff.get_ffmpeg_exe()
folder=Path('Piano');folder.mkdir(exist_ok=True)
freq=440*2**((np.array([60,62,64,65,67,69,71,72])-69)/12)
sr=24000
def synth(notes):
    parts=[]
    for k in notes:
        t=np.arange(sr//2)/sr
        y=sum(a*np.sin(2*np.pi*freq[k]*m*t)*np.exp(-t*(3+m)) for m,a in enumerate([0,.55,.19,.11,.06,.03]) if m)
        parts.append(y*np.minimum(t*300,1)*np.minimum((.5-t)*80,1))
    return np.concatenate(parts).astype('<f4')
def hear(a):
    x=a.reshape(-1,sr//2)
    return np.argmin(abs(freq[None,:]-2*np.abs(np.fft.rfft(x)).argmax(1)[:,None]),axis=1)
def draw(note,j):
    im=np.zeros((720,1280,3),np.uint8)
    im[:]=[30,24,22]
    cv.rectangle(im,(58,108),(1222,629),(17,14,12),-1)
    cv.line(im,(70,117),(1210,117),(44,61,137),8)
    depth=int(15*min(1,(j+1)/2,(12-j)/3))
    for i in range(8):
        x=72+142*i;active=i==note;y=591+(depth if active else 0)
        cv.rectangle(im,(x,123),(x+138,y+17),(95,107,111),-1)
        c=np.array([183,212,67] if active else [224,236,239])
        im[123:y,x:x+139]=np.linspace(.62,1,y-123)[:,None,None]*c
        cv.line(im,(x,y),(x+137,y),(230,235,235),2)
        cv.putText(im,'CDEFGABC'[i],(x+54,y-32),cv.FONT_HERSHEY_SIMPLEX,.95,(80,70,50),2,cv.LINE_AA)
    for i in [1,2,4,5,6]:
        x=71+142*i
        cv.rectangle(im,(x-40,123),(x+40,414),(20,16,15),-1)
        im[125:393,x-34:x+34]=np.linspace(68,26,268)[:,None,None]
        cv.line(im,(x-33,394),(x+33,394),(88,86,83),2)
    cv.putText(im,'PIANO    /    C MAJOR',(73,74),cv.FONT_HERSHEY_SIMPLEX,.73,(201,207,211),1,cv.LINE_AA)
    return im
def see(im):
    return int(np.argmin([im[510,140+142*i,2] for i in range(8)]))
def mux(name,a,notes=None,source=None):
    with tempfile.TemporaryDirectory() as tmp:
        if source is None:
            source=str(Path(tmp)/'keys.mp4')
            w=ff.write_frames(source,(1280,720),fps=24,pix_fmt_in='bgr24',codec='libx264',quality=9,macro_block_size=1,ffmpeg_log_level='error');w.send(None)
            for k in notes:
                for j in range(12):w.send(draw(k,j).tobytes())
            w.close()
        path=str(folder/(name+'.mp4'))
        subprocess.run([exe,'-loglevel','error','-y','-i',str(source),'-f','f32le','-ar',str(sr),'-ac','1','-i','-','-map','0:v','-map','1:a','-c:v','copy','-c:a','aac',path],input=a.tobytes(),check=True)
        return path
def vision(path):
    v=cv.VideoCapture(path);notes=[]
    for i in range(int(v.get(7))):
        ok,f=v.read();assert ok
        if i%12==5:notes.append(see(f))
    v.release();return np.array(notes)
melody=[0,2,4,7,5,4,2,1,0,2,4,6,7,4,2,0]
a=synth(melody)
with wave.open(str(folder/'input.wav'),'wb') as w:
    w.setparams((1,2,sr,len(a),'NONE',''));w.writeframes((a*32767).astype('<i2').tobytes())
first=mux('Audio_to_video',a,hear(a))
notes=vision(first)
second=mux('Video_to_audio',synth(notes),source=first)
v=cv.VideoCapture(first);ok,frame=v.read();v.release()
prefix=a[:sr*2];motif=hear(prefix);motif[0]=see(frame)
future=np.r_[motif,7-motif, np.minimum(motif+1,7),motif[::-1]]
third=mux('AV_continuation',np.r_[prefix,synth(future[4:])],future)
for file in [first,second,third]:
    x=vision(file)
    raw=subprocess.check_output([exe,'-loglevel','error','-i',file,'-map','0:a','-ar',str(sr),'-f','f32le','-'])
    y=hear(np.frombuffer(raw,dtype='<f4')[:8*sr])
    assert len(x)==16 and np.array_equal(x,y)
    print(file,len(x))
