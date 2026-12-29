from motion import *
import sys
sys.path.insert(0,'vendor')
import imageio_ffmpeg as ff
@torch.inference_mode()
def forecast(net,a,b,n):
    x=torch.tensor(np.stack([a,b]),device=device).float().permute(0,3,1,2)/255
    gray=(x*x.new_tensor([.114,.587,.299])[None,:,None,None]).sum(1)
    f=net(torch.stack([gray[1]-.5,5*(gray[1]-gray[0])])[None]).clamp(-24,24)
    return stable_frames(b,f[0].permute(1,2,0).cpu().numpy()*net.scale,n)

def stable_frames(frame,velocity,n):
    # Limit local stretching even at the final step. Always sample the original.
    h,w=frame.shape[:2]
    field=cv2.GaussianBlur(velocity.astype(np.float32),(0,0),5)
    field=3*np.tanh(field/3)
    slope=sum(np.max(np.linalg.norm(np.diff(field,axis=k),axis=-1)) for k in [0,1])
    grid=np.indices((h,w),np.float32)[::-1].transpose(1,2,0)
    result=[]
    for i in range(1,n+1):
        gain=i/(1+i*slope/.22)
        result.append(cv2.remap(frame,grid+gain*field,None,cv2.INTER_LANCZOS4,borderMode=cv2.BORDER_REFLECT))
    return result
def getnet():
    net=model();net.load_state_dict(torch.load('motion.pt',map_location=device,weights_only=True));net.scale=json.loads(Path('motion_scale.json').read_text()) if Path('motion_scale.json').exists() else 1
    return net.eval()
def save(frames,p,fps):
    h,w=frames[0].shape[:2]
    out=ff.write_frames(str(p),(w,h),fps=fps,codec='libx264',pix_fmt_in='bgr24',macro_block_size=1,output_params=['-crf','14'],quality=None)
    out.send(None)
    for f in frames:out.send(f.tobytes())
    out.close()
def extend(src,path):
    from collections import deque
    v=cv2.VideoCapture(str(src));fps=v.get(5) or 10
    frames=deque(maxlen=30)
    for _ in range(900):
        ok,f=v.read()
        if not ok:break
        h,w=f.shape[:2];r=min(1,960/max(h,w))
        frames.append(cv2.resize(f,(int(w*r)//2*2,int(h*r)//2*2)))
    v.release()
    if len(frames)<2:raise ValueError('Need video with two frames')
    save(list(frames)+forecast(getnet(),frames[-2],frames[-1],5),path,fps)
if __name__=='__main__':
    net=getnet()
    v=cv2.VideoCapture('pedestrians.avi');v.set(1,610)
    v.set(1,600)
    valid=[v.read()[1] for _ in range(10)]
    metrics={}
    for scale in [.1,.2,.3,.4,.5,.75,1]:
        net.scale=scale
        metrics[scale]=np.mean([cv2.PSNR(valid[i+1],forecast(net,valid[i-1],valid[i],1)[0]) for i in range(1,9)])
    net.scale=max(metrics,key=metrics.get)
    print(net.scale)
    Path('motion_scale.json').write_text(json.dumps(net.scale))
    frames=[v.read()[1] for _ in range(180)]
    scores=[]
    for i in range(1,176,3):
        a,b,y=frames[i-1:i+2]
        pred=forecast(net,a,b,1)[0]
        scores.append([cv2.PSNR(y,b),cv2.PSNR(y,pred)])
    print(np.mean(scores,0))
    Path('motion_scores.json').write_text(json.dumps(dict(count=len(scores),copy_vs_predicted_psnr=np.mean(scores,0).tolist())))
    clip=frames[120:140]
    future=forecast(net,*clip[-2:],5)
    save(clip+future,'samples/motion.mp4',10)
    cv2.imwrite('prediction.jpg',future[0])
    from generate import generate,write
    save(clip,'examples/motion_input.mp4',10)
    old=generate('videopoet',[54],'continue','examples/motion_input.mp4')[0]
    write(old,'samples/motion_old.mp4')
    cv2.imwrite('before_after.jpg',np.hstack([cv2.resize(f,(384,288)) for f in [old[2][:,:,::-1],future[0],frames[140]]]))
