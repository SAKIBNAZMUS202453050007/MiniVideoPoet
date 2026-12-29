from jade_score import *
from jade_motion import frame
import cv2 as c,sys
sys.path.insert(0,'../vendor')
import imageio_ffmpeg as ff
base=c.resize(c.imread('Guzheng.png'),(1280,720),interpolation=c.INTER_AREA)
w=ff.write_frames('JadeLake_performance.mp4',(1280,720),fps=24,quality=9,macro_block_size=1,audio_path='JadeLake.wav',audio_codec='aac',output_params=['-b:a','192k','-movflags','+faststart'])
w.send(None)
petals=np.random.default_rng(13).uniform(size=(48,6))
for j in range(240):
 t=j/24;f=c.resize(frame(t),(1280,720),interpolation=c.INTER_AREA)
 for x,y,z,p,q,r in petals:
  u=int((x*1600+24*t+40*np.sin(t*1.6+q*6))%1600-160)
  v=int((y*880+(35+65*z)*t+9*np.cos(3*t+p*6))%880-80)
  if 455<u<740 and v<308:continue
  s=2+6*z*z; b=int(s+4);roi=f[v-b:v+b,u-b:u+b]
  if roi.shape[:2]!=(2*b,2*b):continue
  roll=3*t+6*p
  a=roi.copy()
  c.ellipse(a,(b,b),(round(s),max(1,round(s*.6*abs(np.sin(roll))))),180*q+65*np.sin(roll),0,360,(192+50*r,158+57*r,255),-1,c.LINE_AA)
  roi[:]=c.addWeighted(c.GaussianBlur(a,(3,3),.55),.69,roi,.31,0)
 for on,n in notes:
  dt=t-on
  if not 0<=dt<.62:continue
  a=f[535:650,180:560];k=(n-50)/24
  x=np.arange(380);y=97-57*k-x*(.04+.025*k)+np.sin(np.pi*x/380)*np.exp(-6*dt)*4*np.sin(dt*57)
  layer=a.copy()
  c.polylines(layer,[np.int32(np.column_stack((x,y)))],False,(179,225,255),2,c.LINE_AA)
  g=.87*np.exp(-5*dt);a[:]=c.addWeighted(layer,g,a,1-g,0)
 w.send(c.cvtColor(f,c.COLOR_BGR2RGB).tobytes())
w.close()
