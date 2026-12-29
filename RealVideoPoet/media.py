from pathlib import Path
import torch, cv2, numpy as np, json
from codec import VQVAE, SuperRes

device="cuda" if torch.cuda.is_available() else "cpu"
def load(cls,path):
    model=cls()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return model.eval().to(device)

def read(path):
    if Path(path).suffix.lower() in ('.png','.jpg','.jpeg','.webp'):
        im=cv2.imread(str(path))
        if im is None: raise ValueError("Cannot read image")
        return cv2.resize(im,(64,64),interpolation=cv2.INTER_AREA)[None,:,:,::-1].copy()
    cap=cv2.VideoCapture(str(path))
    frames=[]
    while True:
        ok, frame=cap.read()
        if not ok: break
        frames.append(cv2.resize(frame,(64,64),interpolation=cv2.INTER_AREA)[:,:,::-1])
    cap.release()
    if not frames: raise ValueError("Cannot decode input video")
    return np.stack(frames)

@torch.no_grad()
def encode(frames):
    model=load(VQVAE,'vqvae64.pt')
    x=torch.tensor(np.ascontiguousarray(frames),device=device).float().permute(0,3,1,2)/127.5-1
    return torch.cat([model.encode(b) for b in x.split(32)]).cpu().numpy()

if __name__=="__main__":
    frames=read("pedestrians.avi")
    n=len(frames)//16
    codes=encode(frames[:16*n]).reshape(n,16,8,8)
    from transformers import AutoTokenizer,T5EncoderModel
    t=AutoTokenizer.from_pretrained("t5-small")
    m=T5EncoderModel.from_pretrained("t5-small").eval()
    with torch.no_grad():
        v=m(**t("people walking along a street",return_tensors="pt")).last_hidden_state.mean(1)
    np.savez_compressed("walking.npz",codes=codes,text=torch.nn.functional.normalize(v).numpy())
    print(n,"walking clips")
