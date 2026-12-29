"""Run after Studio Trio sampling, in the same Kaggle session. No GPU needed."""
import sys, subprocess, tempfile
from pathlib import Path
import cv2
import numpy as np
base=Path('/kaggle/temp')
sys.path.insert(0,str(base/'wanlib') if base.exists() else str(Path(__file__).resolve().parent/'vendor'))
import imageio_ffmpeg as ff

def master(first,second,music,target):
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        out=Path(tmp)/'verified.mp4'
        writer=ff.write_frames(str(out),(1280,720),fps=12,codec='libx264',
            macro_block_size=1,quality=9,audio_path=str(music),audio_codec='aac',
            output_params=['-af','atrim=duration=10,asetpts=PTS-STARTPTS,afade=t=out:st=9.3:d=0.7','-ar','48000','-b:a','192k','-movflags','+faststart'])
        writer.send(None)
        try:
            for j,path in enumerate([first,second]):
                cap=cv2.VideoCapture(str(path))
                try:
                    assert cap.get(7)==61
                    for i in range(61):
                        ok,f=cap.read()
                        assert ok and f.shape==(720,1280,3)
                        if (j==1 and i in (0,60)):continue
                        writer.send(cv2.cvtColor(f,cv2.COLOR_BGR2RGB).tobytes())
                finally:cap.release()
        finally:writer.close()
        cap=cv2.VideoCapture(str(out))
        assert cap.get(5)==12 and all(cap.read()[0] for _ in range(120)) and not cap.read()[0]
        cap.release()
        audio=subprocess.check_output([ff.get_ffmpeg_exe(),'-v','error','-i',str(out),'-map','0:a:0','-ac','1','-ar','48000','-f','f32le','-'])
        samples=np.frombuffer(audio,dtype='<f4')
        print('120 frames, 10 seconds. Decoded audio seconds',len(samples)/48000)
        assert abs(len(samples)-480000)<=1024 and np.std(samples)>0.0001
        out.rename(target)

if __name__=='__main__':
    if '--test' in sys.argv:
        with tempfile.TemporaryDirectory() as tmp:
            test=Path('TrioLab/Trio_audio.mp4')
            master(test,test,Path('TrioLab/Chamber_edit10.mp4'),Path(tmp)/'test.mp4')
    else:
        master(base/'c1.mp4',base/'c2.mp4',Path('/kaggle/working/trio2_music.m4a'),Path('/kaggle/working/Trio10_verified.mp4'))
