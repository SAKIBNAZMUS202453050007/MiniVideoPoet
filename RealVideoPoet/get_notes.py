from pathlib import Path
import urllib.request as u,concurrent.futures
p=Path('Duet/notes');p.mkdir(exist_ok=True,parents=True)
def get(arg):
 k,n=arg
 file=p/(k+n+'.mp3')
 if file.exists():return
 url='https://raw.githubusercontent.com/nbrosowsky/tonejs-instruments/master/samples/'+k+'/'+n+'.mp3'
 with u.urlopen(url,timeout=35) as f:b=f.read()
 assert len(b)>1024 and b[:1]!=b'<'
 file.write_bytes(b)
 print(file,len(b))
with concurrent.futures.ThreadPoolExecutor(5) as ex:list(ex.map(get,[(k,n) for k in ['piano','violin'] for n in ['C4','E4','G4','A4','C5','E5','G5','A5']]))
