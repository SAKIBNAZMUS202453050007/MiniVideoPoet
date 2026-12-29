"""Image-only transfer test. Only frame zero reaches the model."""
import cv2,json,numpy as np
from pathlib import Path
from detail import apply_detail
def test(name,start):
    v=cv2.VideoCapture('examples/'+name+'.mp4')
    fps=v.get(5)
    def frame(t):
        v.set(1,round(t*fps))
        ok,f=v.read()
        assert ok
        return cv2.resize(f,(960,540),interpolation=cv2.INTER_AREA)
    x=frame(start)
    ref=[frame(start+i/10) for i in range(1,11)]
    v.release()
    src='examples/'+name+'_still.png'
    dst='samples/'+name+'_image.mp4'
    cv2.imwrite(src,x)
    apply_detail(src,dst,'image')
    v=cv2.VideoCapture(dst)
    pred=[v.read()[1] for i in range(11)]
    assert all(p is not None for p in pred) and not v.read()[0]
    v.release()
    score=lambda a,b:float(np.mean([cv2.PSNR(u,w) for u,w in zip(a,b)]))
    return dict(start_seconds=start,frames=len(pred),psnr_model=score(pred[1:],ref),psnr_static=score([x]*10,ref),change_model=float(cv2.absdiff(pred[0],pred[-1]).mean()),change_real=float(cv2.absdiff(x,ref[-1]).mean()))
if __name__=='__main__':
    result={n:test(n,t) for n,t in [('Kobe',4.5),('NightRoad',6)]}
    print(result)
    Path('city_metrics.json').write_text(json.dumps(result,indent=2))
