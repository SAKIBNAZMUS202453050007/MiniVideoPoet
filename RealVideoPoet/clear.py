"""Source-resolution non-neural editing previews, separate from token model results."""
import cv2, numpy as np,sys
from pathlib import Path
sys.path.insert(0,'vendor')
import imageio_ffmpeg as ff
from collections import deque

def clear(src,mode,path):
    if Path(src).suffix.lower() in ['.png','.jpg','.jpeg','.webp']:
        im=cv2.imread(str(src))
        if im is None:raise ValueError('Invalid image')
        frames=[im];fps=24
    else:
        v=cv2.VideoCapture(str(src));fps=v.get(5) or 24
        frames=deque(maxlen=int(min(90,max(4,3*fps))))
        for _ in range(900):
            ok,f=v.read()
            if not ok:break
            if max(f.shape[:2])>1280:
                r=1280/max(f.shape[:2]);f=cv2.resize(f,None,fx=r,fy=r,interpolation=cv2.INTER_AREA)
            frames.append(f)
        v.release()
        if not frames:raise ValueError('Invalid video')
    h,w=frames[-1].shape[:2]
    scale=min(1,1280/max(h,w))
    w,h=int(w*scale)//2*2,int(h*scale)//2*2
    if min(w,h)<32:raise ValueError('Source too small')
    def fit(f):return cv2.resize(f,(w,h),interpolation=cv2.INTER_AREA)
    def stream():
        if mode=='image':
            f=fit(frames[-1])
            for i in range(96):
                a=(1-np.cos(np.pi*i/95))/2
                yield cv2.warpAffine(f,cv2.getRotationMatrix2D((.62*w,.55*h),0,1+.12*a),(w,h),flags=cv2.INTER_LANCZOS4)
            return
        if len(frames)<2:raise ValueError('Choose a video')
        for f in frames:
            f=fit(f)
            if mode=='style':
                g=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY)
                ink=cv2.adaptiveThreshold(cv2.medianBlur(g,5),255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY,9,5)
                f=cv2.bitwise_and(cv2.bilateralFilter(f,7,65,65),f,mask=ink)
            yield f
        if mode=='continue':
            g=lambda f:cv2.cvtColor(fit(f),cv2.COLOR_BGR2GRAY)
            flow=cv2.calcOpticalFlowFarneback(g(frames[-1]),g(frames[-2]),None,.5,4,19,4,7,1.5,0)
            grid=np.indices((h,w),np.float32)[::-1].transpose(1,2,0)
            from predict_motion import stable_frames
            yield from stable_frames(f,flow,5)
    out=ff.write_frames(str(path),(w,h),fps=24 if mode=='image' else fps,codec='libx264',pix_fmt_in='bgr24',macro_block_size=1,output_params=['-crf','15','-movflags','+faststart'],quality=None)
    out.send(None)
    try:
        for f in stream():out.send(f.tobytes())
    finally:out.close()
if __name__=='__main__':
    v=cv2.VideoCapture('pedestrians.avi')
    v.set(1,765);ok,f=v.read();v.release()
    cv2.imwrite('examples/street.png',f)
    for mode in ['image','continue','style']:
        clear('examples/street.png' if mode=='image' else 'pedestrians.avi',mode,'samples/clear_'+mode+'.mp4')
