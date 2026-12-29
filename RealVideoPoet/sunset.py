import torch as T,math,cv2 as cv,numpy as np,subprocess,sys
from score_trio import exe
T.set_default_device('cuda')
H,W=1080,1920
Y,X=T.meshgrid(T.arange(H).float(),T.arange(W).float(),indexing='ij')
x=(X-530)/1500;y=(Y-581)/1500
def col(v):return T.tensor(v,dtype=T.float32)
def mix(a,b,w):return a+(b-a)*w[...,None]
def sat(z):return z.clamp(0,1)
def noise(x,y):
 i=x.floor();j=y.floor();u=x-i;v=y-j;u=u*u*(3-2*u);v=v*v*(3-2*v)
 def h(i,j):return T.frac(T.sin(i*17.13+j*73.57)*3157).abs()
 return (1-v)*((1-u)*h(i,j)+u*h(i+1,j))+v*((1-u)*h(i,j+1)+u*h(i+1,j+1))
def sky(x,y):
 a=mix(col([255,190,139]),col([105,126,172]),sat(-y*2.3)**.8)
 r=((x*x+(y+.053)**2)**.5)
 a+=T.exp(-r*7)[...,None]*col([49,65,42])+T.exp(-r*24)[...,None]*col([60,63,59])
 a+=sat((.016-r)*1200)[...,None]*col([195,181,180])
 return a
bg=sky(x,y)
n=sum(noise(x*4*2**i,y*19*2**i)*.61**i for i in range(7))
bg=mix(bg,mix(col([255,183,136]),col([149,112,142]),sat((n-1.3)*2)),sat((n-1.17)*3)*sat(-y*12)*sat(x.abs()*4-y*2)*.78)
for i in range(3):
 ridge=sum(noise(x*6*2**k+17*i,x*0+1)*.52**k for k in range(6))
 bg=mix(bg,col([167-22*i,119-14*i,129-12*i]),sat((y+.09*sat((x-.15)*1.4)*ridge-.014*i)*1600)*.75)
R=H-581;xx=x[-R:];yy=y[-R:].clamp(min=.0001)
D=2/yy;A=xx*D
rng=np.random.default_rng(810)
waves=[(float(k),rng.uniform(-1,1),rng.random()*6.28) for k in np.geomspace(1.6,420,33)]
def frame(t):
 u=T.zeros_like(A);v=u.clone()
 for k,d,p in waves:
  b=math.cos(d);c=math.sin(d)
  w=T.sin(k*(b*A+c*D)-math.sqrt(9.81*k)*t+p)*.022*sat(yy*yy*1100/k)
  u+=w*b;v+=w*c
 # Reflect sky about the varying surface normal
 rx=xx+2*u*yy;ry=-yy+2*v
 a=sky(rx,ry)
 a=mix(a,col([42,73,108]),sat(yy*1.75+.31+v*4+u*.8))
 a+=T.exp(-((rx/.067)**2+((ry+.053)/.105)**2))[...,None]*col([87,74,51])
 a+=T.exp(-((rx/.021)**2+((ry+.053)/.025)**2))[...,None]*col([370,328,253])
 # hull reflection
 bx=1390-t*44;by=737+4*math.sin(t*2)
 z=Y[-R:]-by
 a=mix(a,col([49,48,67]),sat((185-(X[-R:]-bx+u*710).abs()-z*.32)/14)*sat(z/7)*T.exp(-z.clamp(min=0)/138)*.85)
 f=bg.clone();f[-R:]=a
 f=(f*(1-.105*((x-.25)**2+y*y))[...,None]).clamp(0,255).byte().cpu().numpy()
 f[581:]=cv.GaussianBlur(f[581:],(5,5),.82);angle=.023*math.sin(t*1.9)
 def pt(x,y):return (int(bx+x-y*angle),int(by+y+x*angle))
 def line(a,b,color,w=1):cv.line(f,pt(*a),pt(*b),color,w,cv.LINE_AA)
 def poly(q,color):cv.fillPoly(f,[np.array([pt(*p) for p in q])],color,cv.LINE_AA)
 dark=(50,49,64)
 for a1,b1 in [((-210,-53),(-16,-551)),((-16,-551),(179,-50)),((-16,-551),(-16,-46))]:line(a1,b1,dark,2)
 line((-16,-558),(-16,-47),dark,5)
 for left,right,top,base in [(-194,-25,-524,-92),(-9,154,-544,-100)]:
  def edge(q,r):
   return (int(-16+q*(left+(right-left)*r+16)+15*math.sin(math.pi*q)*math.sin(math.pi*r)),int(top+(base-top)*q+(r-.5)*q*19))
  for h in range(64):
   r=h/64
   k=.58+.39*math.sin((r+.17)*math.pi*.8) if left< -10 else .93-.37*r+.04*math.sin(6*r+t)
   poly([edge(0,0),edge(1,r),edge(1,r+.021)],tuple(int(m*k) for m in (254,225,200)))
  for j in range(1,10):line(edge(j/10,0),edge(j/10,1),(167,142,132))
  line(edge(1,0),edge(1,1),dark,3)
 line((-16,-86),(165,-86),dark,5)
 poly([(-122,-48),(-78,-71),(48,-74),(100,-47)],(228,197,171))
 for j in range(4):poly([(-80+j*37,-65),(-53+j*37,-65),(-49+j*37,-55),(-85+j*37,-55)],dark)
 poly([(-217,-59),(-80,-43),(185,-53),(166,-12),(136,0),(-143,0),(-181,-18)],dark)
 poly([(-216,-56),(-78,-41),(184,-51),(174,-28),(-174,-23)],(209,192,185))
 for j in range(-190,181,37):line((j,-48),(j,-68),dark)
 line((-211,-70),(180,-68),dark)
 for j in range(180):
  m=(j*37+t*71+j*j*.72)%370
  line((140+m,1+8*math.sin(j+t*2)),(152+m,2+8*math.sin(j+t*2)),(180,164,161))
 return f
if __name__=='__main__':
 cv.imwrite('TrioLab/sail.jpg',frame(1)[:,:,::-1])
 if len(sys.argv)>1:
  with subprocess.Popen([exe,'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','24','-i','-','-c:v','libx264','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart','TrioLab/Sunset.mp4'],stdin=subprocess.PIPE) as proc:
   for i in range(144):proc.stdin.write(frame(i/24).tobytes())
   proc.stdin.close();assert proc.wait()==0

