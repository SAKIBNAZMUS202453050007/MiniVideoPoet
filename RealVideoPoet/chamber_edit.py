from pathlib import Path
import numpy as np,cv2,sys,subprocess,json
sys.path.insert(0,'vendor')
import imageio_ffmpeg
ff=imageio_ffmpeg.get_ffmpeg_exe()
def assemble(inputs,audio,dest):
    # Map 122 frames onto a 10-second timeline, keeping both camera takes.
    vf=';'.join(f'[{i}:v]trim=end_frame=61,settb=1/122,setpts=N*10[v{i}]' for i in range(2))
    vf+=';[v0][v1]concat=n=2:v=1:a=0,settb=1/122,setpts=N*10,tpad=stop_mode=clone:stop_duration=0.25,fps=30,trim=end_frame=300[v]'
    subprocess.run([ff,'-v','error','-y','-i',inputs[0],'-i',inputs[1],'-i',audio,'-filter_complex',vf,'-map','[v]','-map','2:a','-af','atrim=end=10,afade=t=out:st=9.4:d=0.6','-c:a','aac','-b:a','192k','-c:v','libx264','-crf','14','-movflags','+faststart',dest],check=True)
    cap=cv2.VideoCapture(dest)
    assert cap.get(5)==30 and cap.get(7)==300
    last=[]
    for i in range(300):
        ok,f=cap.read()
        assert ok and f.shape==(720,1280,3)
        if i>=270:last.append(cv2.resize(f,(320,180)))
    assert np.abs(np.diff(np.array(last,dtype=float),axis=0)).mean()>.03
    a=np.frombuffer(subprocess.check_output([ff,'-v','error','-i',dest,'-vn','-ac','1','-ar','24000','-f','f32le','-']),'<f4')
    assert abs(len(a)-240000)<1200 and a.std()>.001
    print(dest, len(a)/24000, a.std())
if __name__=='__main__':
    assemble(['TrioLab/Trio3_audio.mp4','TrioLab/Trio2_audio.mp4'],'TrioLab/chamber.m4a','TrioLab/Chamber_edit10.mp4')
