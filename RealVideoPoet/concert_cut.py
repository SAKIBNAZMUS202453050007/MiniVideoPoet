import cv2 as c,numpy as np,sys,subprocess as sp
sys.path.insert(0,'vendor')
import imageio_ffmpeg as ff
exe=ff.get_ffmpeg_exe()
root='TrioLab/'
src=root+'Chamber_smooth_edit10.mp4'
dst=root+'Chamber_directors_cut.mp4'
# Preserve opening and wide ensemble. Cut to synchronized solos at 6.25 and 8.125 seconds.
graph='[0:v]split=3[a][b][c];[a]trim=end_frame=150,setpts=PTS-STARTPTS[wide];[b]trim=start_frame=150:end_frame=195,setpts=PTS-STARTPTS,crop=576:324:0:184,scale=1280:720:flags=lanczos[bow];[c]trim=start_frame=195,setpts=PTS-STARTPTS,crop=512:288:768:62,scale=1280:720:flags=lanczos[flute];[wide][bow][flute]concat=n=3:v=1:a=0[v]'
sp.run([exe,'-v','error','-y','-i',src,'-filter_complex',graph,'-map','[v]','-map','0:a','-c:a','copy','-c:v','libx264','-crf','14','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',dst],check=True)
def sound(p):return sp.check_output([exe,'-v','error','-i',p,'-vn','-f','s16le','-'])
assert sound(src)==sound(dst)
v=c.VideoCapture(dst);assert v.get(5)==24
a=[]
for k in range(240):
 ok,f=v.read();assert ok
 if k in [120,149,150,164,180,194,195,210,239]:a.append(c.resize(f,(352,198),interpolation=c.INTER_AREA))
assert not v.read()[0]
c.imwrite(root+'concert_cut.jpg',np.vstack([np.hstack(a[i:i+3]) for i in [0,3,6]]))

