from generate import *
import cv2
from PIL import Image
Path('examples').mkdir(exist_ok=True)
frames=read('pedestrians.avi')[-16:]
Image.fromarray(frames[0]).save('examples/input.png')
write(np.stack([cv2.resize(x,(128,128)) for x in frames]),'examples/input.mp4')
for mode in ['image','continue','inpaint']:
    out=generate('videopoet',[54],mode,'examples/input.png' if mode=='image' else 'examples/input.mp4')[0]
    write(out,'samples/'+mode+'.mp4')
    print(mode,len(out))
