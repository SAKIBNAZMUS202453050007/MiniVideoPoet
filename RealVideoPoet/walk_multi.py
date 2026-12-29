from walk_review import *
def motion(a,b):
 def estimate(s):
  shape=(1280//s,720//s)
  def down(x):return cv.resize(gray(x),shape,interpolation=cv.INTER_AREA)
  return cv.resize(dis.calc(down(a),down(b),None),(1280,720))*s
 return .25*estimate(1)+.45*estimate(2)+.30*estimate(4)
def interp(a,b,ab,ba,t):
 u=grid-t*(1-t)*ab+t*t*ba
 v=grid+(1-t)**2*ab-t*(1-t)*ba
 def get(x,g):return cv.remap(x,g,None,cv.INTER_CUBIC,borderMode=cv.BORDER_REFLECT_101)
 return cv.addWeighted(get(a,u),1-t,get(b,v),t,0)
import walk_review
walk_review.motion=motion;walk_review.interp=interp
render('Multi.mp4',4,4,12)
cap=cv.VideoCapture(str(o/'Walk24.mp4'));print(cap.get(5),sum(cap.grab() for _ in range(122)))
