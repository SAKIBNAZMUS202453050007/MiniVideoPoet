"""Inference for the official RealESRGAN_x4plus RRDBNet checkpoint."""
import sys,torch,cv2,numpy as np
import torch.nn.functional as F
from pathlib import Path
sys.path.insert(0,'vendor')
import imageio_ffmpeg as ff

@torch.inference_mode()
def enhance(src):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    dtype=torch.float16 if device=='cuda' else torch.float32
    weights=Path('RealESRGAN_x4plus.pth')
    if not weights.exists():
        torch.hub.download_url_to_file('https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth',str(weights))
    params=torch.load(weights,map_location='cpu',weights_only=True)
    sd={k:v.to(device,dtype) for k,v in params['params_ema'].items()}
    def conv(x,key):
        return F.conv2d(x,sd[key+'.weight'],sd[key+'.bias'],padding=1)
    def act(x):
        return F.leaky_relu(x,0.2,inplace=True)
    def rrdb(x):
        start=conv(x,'conv_first')
        x=start
        for block in range(23):
            skip=x
            for j in (1,2,3):
                features=[x]
                for i in range(1,6):
                    y=conv(torch.cat(features,dim=1),f'body.{block}.rdb{j}.conv{i}')
                    if i<5:features.append(act(y))
                x=x+0.2*y
            x=skip+0.2*x
        x=start+conv(x,'conv_body')
        for i in (1,2):x=act(conv(F.interpolate(x,scale_factor=2,mode='nearest'),f'conv_up{i}'))
        return conv(act(conv(x,'conv_hr')),'conv_last')
    video=cv2.VideoCapture(str(src))
    fps=video.get(cv2.CAP_PROP_FPS)
    n=int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    assert n and fps>0
    out=src.with_name(src.stem.replace('_native','')+'_RealESRGAN_1080p.mp4')
    writer=ff.write_frames(str(out),(1920,1080),fps=fps,codec='libx264',quality=9,macro_block_size=1,ffmpeg_log_level='error')
    writer.send(None)
    try:
        for i in range(n):
            ok,frame=video.read()
            assert ok
            h,w=frame.shape[:2]
            img=torch.from_numpy(frame[:,:,::-1].copy()).permute(2,0,1)[None].to(device,dtype)/255
            dst=np.empty((h*4,w*4,3),np.uint8)
            for y in range(0,h,240):
                for x in range(0,w,240):
                    top,left=max(0,y-24),max(0,x-24)
                    bottom,right=min(h,y+240),min(w,x+240)
                    tile=rrdb(img[:,:,top:bottom+24,left:right+24])
                    crop=tile[0,:,4*(y-top):4*(bottom-top),4*(x-left):4*(right-left)]
                    assert torch.isfinite(crop).all()
                    dst[4*y:4*bottom,4*x:4*right]=crop.float().clamp(0,1).mul(255).round().byte().permute(1,2,0).cpu().numpy()
            canvas=np.zeros((1080,1920,3),np.uint8)
            ratio=min(1920/w,1080/h)
            ww,hh=round(w*ratio),round(h*ratio)
            a,b=(1080-hh)//2,(1920-ww)//2
            canvas[a:a+hh,b:b+ww]=cv2.resize(dst,(ww,hh),interpolation=cv2.INTER_AREA)
            writer.send(canvas.tobytes())
            print(i+1,n,flush=True)
    finally:
        writer.close()
        video.release()
if __name__=='__main__':enhance(Path(sys.argv[1]))
