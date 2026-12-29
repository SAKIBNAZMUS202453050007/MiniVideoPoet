import hashlib,urllib.request,urllib.parse
from pathlib import Path
name="L'Enfant_Plaza_escalator_violinist.webm"
h=hashlib.md5(name.encode()).hexdigest()
url=f'https://upload.wikimedia.org/wikipedia/commons/{h[0]}/{h[:2]}/'+urllib.parse.quote(name)
print(url)
d=urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'StudentAVDemo/1.0 (coursework)'}),timeout=35).read()
assert d.startswith(b'\x1aE\xdf\xa3')
Path('Violin').mkdir(exist_ok=True)
Path('Violin/source.webm').write_bytes(d)
