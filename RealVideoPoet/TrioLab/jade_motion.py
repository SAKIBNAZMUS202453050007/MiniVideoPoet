import cv2 as c,numpy as np,sys
from jade_score import notes
sys.path.insert(0,'../vendor')
import imageio_ffmpeg as ff
c.setNumThreads(3)
img=c.imread('Guzheng.png')
H,W=350,340
Y,X=np.indices((H,W),dtype='f')
# silhouette coordinates relative to each sleeve
profiles=[
[(40,129),(45,108),(55,88),(69,74),(87,68),(103,69),(125,78),(163,103),(186,111),(234,121),(242,124),(258,138),(283,156),(288,163),(294,200),(292,223),(288,235),(281,236),(275,230),(273,220),(266,220),(262,246),(256,257),(250,256),(244,250),(239,255),(231,255),(225,246),(222,222),(212,192),(194,183),(207,231),(207,242),(201,245),(195,241),(185,222),(168,184),(143,172),(126,161),(111,142),(91,138)],
[(64,205),(63,159),(68,144),(78,134),(90,129),(109,127),(150,135),(160,140),(172,153),(200,167),(226,180),(266,196),(270,201),(275,228),(270,250),(266,259),(260,257),(256,248),(258,228),(255,225),(254,250),(247,280),(241,283),(235,280),(233,272),(235,246),(233,242),(231,267),(223,292),(217,295),(209,291),(207,283),(211,253),(210,224),(193,223),(195,259),(193,282),(189,291),(182,290),(176,282),(172,245),(165,225),(155,208),(142,221),(134,226),(144,246),(142,258),(136,270),(130,269),(121,250),(102,221),(97,200)]]
# anatomical flexion chains: joint and fingertip coordinates
chains=[[(164,163,187,211,201,242),(211,173,229,213,236,252),(243,178,254,216,254,254),(270,162,282,202,285,232)],[(107,186,122,227,134,265),(169,206,182,248,186,288),(217,212,222,251,216,291),(241,213,245,249,241,280),(260,207,266,229,265,256)]]
def sample(a,x,y):
 return c.remap(a,x.astype('f'),y.astype('f'),c.INTER_LINEAR,borderMode=c.BORDER_REFLECT)
def rig(i,x0):
 tex=img[500:850,x0:x0+W].copy()
 mask=c.fillPoly(np.zeros((H,W),np.uint8),[np.int32(profiles[i])],255)
 if not i:c.fillPoly(mask,[np.int32([(261,175),(266,178),(271,199),(266,193)])],0)
 bg=c.inpaint(tex,c.dilate(mask,np.ones((7,7),np.uint8)),5,c.INPAINT_TELEA)
 # continue exposed string bed along the perspective lines
 left,right=(102,278) if i else (173,296)
 l=np.array([262,267,274,280,286,292,300] if i else [232,236,241,246,252,259,265])
 r=np.array([280,286,294,300,307,313,321] if i else [224,229,234,240,245,252,260])
 q=np.clip((X-left)/(right-left),0,1)
 line=l[0]*(1-q)+r[0]*q
 a=np.empty_like(Y);b=a.copy()
 for k in range(W):
  knots=l*(1-q[0,k])+r*q[0,k]
  a[:,k]=np.interp(Y[:,k],knots,l)
  b[:,k]=np.interp(Y[:,k],knots,r)
 bed=sample(tex,X*0+left,a)*(1-q[:,:,None])+sample(tex,X*0+right,b)*q[:,:,None]
 use=(Y>=line)&(c.dilate(mask,np.ones((7,7),np.uint8))>0)
 mix=np.clip((Y-line+1)/2,0,1)*np.clip((line+34-Y)/8,0,1)*np.clip((X-left)/10,0,1)*np.clip((right-X)/10,0,1)
 bg[:]=bg*(1-mix[:,:,None])+bed*mix[:,:,None]
 alpha=c.GaussianBlur(mask,(5,5),.85).astype('f')/255
 # project a rounded hand surface with depth in camera pixels
 depth=np.sqrt(np.maximum(0,1-((X-174)/128)**2-((Y-164)/82)**2))*32
 skin=np.clip((X-[53,70][i])/122,0,1)
 skin=skin*skin*(3-2*skin)
 bones=[]
 for x,y,m,n,u,v in chains[i]:
  frac=np.clip((Y-y)/(v-y),0,1)
  center=x+(m-x)*np.minimum(frac*2,1)+(u-m)*np.maximum(0,frac*2-1)
  bones.append(np.exp(-((X-center)/14)**2)*frac)
 weights=np.stack(bones);weights/=np.maximum(.32,weights.sum(0))
 return tex,bg,alpha,skin,depth,weights
rigs=[rig(i,x) for i,x in enumerate([320,1200])]
times,pitches=np.array(notes).T
def render(i,t):
 tex,bg,alpha,skin,z,weights=rigs[i]
 dt=t-times
 pressure=np.exp(-((dt-.01)/(.072 if not i else .15))**2)
 if i:pressure*=np.array([.95 if k%3==1 else .25 for k in range(len(dt))])
 p=pressure.max()
 travel=np.interp(t,times,pitches)-62
 # wrist rotation and vertical lift
 a=(-.083+.09*p+.014*np.sin(4*t)) if not i else (-.06+.078*p+.022*np.sin(t*4))
 b=.08*np.sin(t*3+i)+.055*p
 ox,oy=[(85,109),(86,166)][i]
 u=X-ox;v=Y-oy
 xx=u*np.cos(a)-v*np.sin(a)
 yy=u*np.sin(a)+v*np.cos(a)
 zz=z*np.cos(b)+yy*np.sin(b)
 dx=skin*(xx-u+8*np.sin(3.5*t+i))
 dy=skin*(yy*np.cos(b)-z*np.sin(b)-v+(-.53*travel if not i else 2*np.sin(5*t)))
 dz=skin*(zz-z)
 for j,(x,y,m,n,end,tip) in enumerate(chains[i]):
  attack=max(pressure[j::len(weights)])
  curl=.21+.10*np.sin(5*t+j)-.32*attack
  for px,py,ang in [(x,y,curl),(m,n,curl*.67)]:
   l=np.maximum(Y-py,0)
   dep=l*.27
   w=weights[j]
   dy+=w*(l*(np.cos(ang)-1)-dep*np.sin(ang))
   dz+=w*(l*np.sin(ang)+dep*(np.cos(ang)-1))
   dx+=w*l*.18*np.sin(ang)
 scale=1250/(1250-dz)
 dx=(X-170+dx)*scale-(X-170);dy=(Y-175+dy)*scale-(Y-175)
 mx,my=X-dx,Y-dy
 for j in range(3):mx,my=X-sample(dx,mx,my),Y-sample(dy,mx,my)
 opacity=sample(alpha,mx,my)[:,:,None]
 return (bg*(1-opacity)+sample(tex,mx,my)*opacity).astype('uint8')
def frame(t):
 f=img.copy()
 for i,x in enumerate([320,1200]):f[500:850,x:x+W]=render(i,t)
 return f
if __name__=='__main__':
 a=[frame(t)[530:820] for t in (.18,.34,1.18,2.47)]
 c.imwrite('motioncheck.jpg',np.vstack([np.hstack([f[:,340:670],f[:,1240:1500]]) for f in a]))

