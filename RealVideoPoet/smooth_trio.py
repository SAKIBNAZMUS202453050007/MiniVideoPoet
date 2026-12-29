from pathlib import Path
import cv2 as cv, numpy as np, sys, subprocess
sys.path.insert(0,"vendor")
import imageio_ffmpeg as ff
root=Path("TrioLab")
out=root/"Chamber_smooth_edit10.mp4"
assert not out.exists()
flow=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
grid=np.indices((720,1280),dtype=np.float32)[::-1].transpose(1,2,0)
def half(a,b):
    x,y=[cv.resize(cv.cvtColor(f,cv.COLOR_BGR2GRAY),(640,360)) for f in (a,b)]
    def warp(f,u,v):
        return cv.remap(f,grid-cv.resize(flow.calc(u,v,None),(1280,720)),None,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT)
    l,r=warp(a,x,y),warp(b,y,x)
    mid=cv.addWeighted(l,.5,r,.5,0)
    bad=cv.GaussianBlur(cv.cvtColor(cv.absdiff(l,r),cv.COLOR_BGR2GRAY),(7,7),0)>24
    mid[bad]=l[bad]
    return mid
w=ff.write_frames(str(out),(1280,720),fps=24,quality=9,macro_block_size=1,audio_path=str(root/'chamber.m4a'),audio_codec='aac',output_params=['-af','atrim=duration=10,afade=t=out:st=9.4:d=0.6','-b:a','192k','-movflags','+faststart'])
w.send(None)
try:
    for name in ('Trio3_audio','Trio2_audio'):
        cap=cv.VideoCapture(str(root/(name+'.mp4')))
        ok,a=cap.read()
        assert ok
        for i in range(60):
            ok,b=cap.read()
            assert ok
            for f in (a,half(a,b)):w.send(cv.cvtColor(f,cv.COLOR_BGR2RGB).tobytes())
            a=b
        cap.release()
finally:w.close()
cap=cv.VideoCapture(str(out))
assert cap.get(5)==24
prev=None
delta=[]
for i in range(240):
    ok,f=cap.read()
    assert ok and f.shape==(720,1280,3)
    if prev is not None:delta.append(cv.absdiff(prev,f).mean())
    prev=f
assert not cap.read()[0]
audio=np.frombuffer(subprocess.check_output([ff.get_ffmpeg_exe(),'-v','error','-i',str(out),'-vn','-ac','1','-ar','24000','-f','f32le','-']),'<f4')
print(len(audio)/24000,audio.std(),min(delta),np.median(delta),delta[119])
assert abs(len(audio)-240000)<1024 and audio.std()>.001
