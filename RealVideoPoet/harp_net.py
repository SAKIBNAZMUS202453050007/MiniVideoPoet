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
    return rrdb
