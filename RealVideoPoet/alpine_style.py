"""Watercolour rendering with motion-compensated temporal smoothing. Run from project root."""
from pathlib import Path
import sys,json,cv2 as cv,numpy as np
sys.path.insert(0,'vendor')
import imageio_ffmpeg as ff
root=Path('Kaggle_output')
def paint(f):
    # Smooth within colour regions, keep structure around the riderless horse.
    smooth=cv.pyrMeanShiftFiltering(f,7,17,maxLevel=1)
    lab=cv.cvtColor(smooth,cv.COLOR_BGR2LAB).astype(np.float32)
    l=lab[:,:,0]
    l+=2.3*np.sin(l*2*np.pi/21)
    lab[:,:,1:]=128+(lab[:,:,1:]-128)*1.24
    base=cv.cvtColor(lab.clip(0,255).astype('uint8'),cv.COLOR_LAB2BGR).astype(np.float32)
    gray=cv.cvtColor(smooth,cv.COLOR_BGR2GRAY).astype(np.float32)
    ink=np.maximum(0,cv.GaussianBlur(gray,(0,0),2.2)-cv.GaussianBlur(gray,(0,0),.75))
    lines=np.minimum(ink*.022,.74)[:,:,None]
    return ((base*[.96,1,.99]+[11,8,14])*(1-lines)+lines*[53,44,31]).astype(np.float32)
def render():
    cap=cv.VideoCapture(str(root/'Alpine.mp4'))
    fps=cap.get(5)
    assert fps==12 and cap.get(7)==61
    rng=np.random.default_rng(49)
    paper=rng.normal(0,2.8,(720,1280,1)).astype('float32')
    xy=np.stack(np.meshgrid(np.arange(1280),np.arange(720)),axis=2).astype('float32')
    flow=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    out=root/'Alpine_Watercolor.mp4'
    writer=ff.write_frames(str(out),(1280,720),fps=fps,codec='libx264',quality=9,macro_block_size=1,ffmpeg_log_level='error')
    writer.send(None)
    rows=[]
    try:
        for i in range(61):
            ok,f=cap.read()
            assert ok and f.shape==(720,1280,3)
            gray=cv.cvtColor(f,cv.COLOR_BGR2GRAY)
            p=paint(f)
            if i:
                maps=xy+flow.calc(gray,prev_gray,None)
                def warp(im):return cv.remap(im,maps,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT)
                err=np.mean(cv.absdiff(f,warp(prev)).astype('float32'),axis=2)
                weight=.50*np.exp(-(err/12)**2)[:,:,None]
                p=p*(1-weight)+warp(prev_p)*weight
            prev_gray,prev,prev_p=gray,f,p
            final=np.clip(p+paper,0,255).astype('uint8')
            writer.send(cv.cvtColor(final,cv.COLOR_BGR2RGB).tobytes())
            if i==30:
                cv.imwrite(str(root/'Alpine.jpg'),f)
                cv.imwrite(str(out.with_suffix('.jpg')),final)
            if i%12==0:rows.append(cv.resize(np.hstack([f,final]),(896,252),interpolation=cv.INTER_AREA))
    finally:
        writer.close()
        cap.release()
    cv.imwrite(str(root/'Alpine_compare.jpg'),np.vstack(rows))
    v=cv.VideoCapture(str(out))
    assert v.get(5)==fps and v.get(7)==61
    for i in range(61):
        ok,f=v.read()
        assert ok and f.shape==(720,1280,3)
    print('61 frames verified in each video')
if __name__=='__main__':render()
