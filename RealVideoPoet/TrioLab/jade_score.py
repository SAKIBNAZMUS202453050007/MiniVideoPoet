import numpy as np, wave
sr=44100
notes=[(0.18,50),(.43,57),(.68,62),(1.18,66),(1.68,69),(1.93,71),(2.18,69),(2.92,66),(3.17,64),(3.42,62),(3.92,57),(4.42,59),(4.67,62),(5.18,54),(5.43,62),(5.68,66),(5.93,69),(6.18,74),(6.68,71),(6.93,69),(7.18,66),(7.68,64),(7.93,66),(8.18,62),(8.22,50)]
def play(notes,path):
 rng=np.random.default_rng(91)
 a=np.zeros((10*sr,2))
 for i,(on,n) in enumerate(notes):
  k=round(on*sr); t=np.arange(min(3*sr,len(a)-k))/sr
  f=440*2**((n-69)/12)
  bend=(.021 if i in (4,7,17,21) else .002)*(1-np.exp(-8*t))*np.sin(26*t)
  phase=2*np.pi*f*np.cumsum(1+bend)/sr
  y=sum(np.sin(h*phase*(1+.000045*h*h))*np.sin(.18*np.pi*h)*np.exp(-(1.65+.53*h)*t)/h**.87 for h in range(1,19))
  y+=.105*rng.normal(size=len(t))*np.exp(-180*t)
  y*=(1-np.exp(-1100*t))*(.76 if n<60 else 1)*rng.uniform(.8,1)
  pan=(n-62)/70
  a[k:k+len(t)]+=y[:,None]*[.8-pan,.8+pan]
 for dt,gain in [(1837,.14),(2981,.17),(5493,.09),(8206,.075),(12941,.05)]:
  a[dt:]+=gain*a[:-dt,::-1]
 a[-sr:]*=np.linspace(1,0,sr)[:,None]**1.5
 with wave.open(path,'wb') as w:
  w.setparams((2,2,sr,0,'NONE',''));w.writeframes((a*28500/np.max(abs(a))).astype('<i2').tobytes())
play(notes,'JadeLake.wav')
