from generate import *
import cv2 as cv, hashlib
from alpine_style import paint
root=Path('Chain');root.mkdir(exist_ok=True)
def digest():return hashlib.sha256(Path('videopoet.pt').read_bytes()).hexdigest()
initial=digest()
src=root/'input.png'
im=cv.imread('examples/Kobe_still.png')
h,w=im.shape[:2];s=min(h,w)
cv.imwrite(str(src),im[(h-s)//2:(h+s)//2,(w-s)//2:(w+s)//2])
def infer(task,p,seed):
 return generate('videopoet',[54],task,str(p),seed,.65)[0]
first=infer('image',src,71)
write(first,root/'animation.mp4')
style=lambda f:paint(f[:,:,::-1].copy()).clip(0,255).astype('uint8')[:,:,::-1].copy()
styled=np.stack([style(f) for f in first])
write(styled,root/'style.mp4')
def extend(a,name):
 for i in range(5):
  path=root/(name+'.mp4')
  write(a,path)
  extra=infer('continue',path,100+i)[2:]
  a=np.concatenate([a,extra[:60-len(a)]])
  print(name,len(a),flush=True)
  if len(a)>=60:break
 write(a,path)
 return a
orig=extend(first,'extended')
chain=extend(styled,'chained')
edited=infer('inpaint',root/'extended.mp4',72)
write(edited,root/'edit.mp4')
assert initial==digest() and len(chain)==60 and np.array_equal(styled,chain[:12])
cv.imwrite(str(root/'review.jpg'),np.vstack([np.hstack(a[[0,5,11,12,22,36,47,59]]) for a in (orig,chain)])[:,:,::-1])
(root/'run.json').write_text(json.dumps(dict(checkpoint=initial,action='Walking',fps=6,model_tasks=['image','continue','inpaint'],style='external watercolor filter',training_during_chain=False,prefix_frames=12,frames=60,variation=float(np.abs(np.diff(chain.astype(float),axis=0)).mean())),indent=2))
