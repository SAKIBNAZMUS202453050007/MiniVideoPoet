import urllib.request as u,concurrent.futures as cf,hashlib,os
from pathlib import Path
base=Path.home()/'.cache/huggingface/hub/models--openai--clip-vit-base-patch32/blobs'
expected='a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f'
dest=Path('clip_chunks')
n=605247071
start=125829120
source=max([*base.glob('*.incomplete'),*(base.parent/'snapshots').glob('*/pytorch_model.bin')],key=lambda p:p.stat().st_size)
head=source.open('rb').read(start)
def download(i):
    path=dest/str(i)
    end=min(i+30000000,n)
    tmp=dest/(str(i)+'.part')
    for attempt in range(12):
        if path.exists() and path.stat().st_size==end-i:return
        a=i+(tmp.stat().st_size if tmp.exists() else 0)
        if a==end:break
        try:
            req=u.Request('https://huggingface.co/openai/clip-vit-base-patch32/resolve/main/pytorch_model.bin?download=true',headers={'Range':f'bytes={a}-{end-1}'})
            with u.urlopen(req,timeout=32) as r:
                assert r.status==206 and r.headers.get("Content-Range","").startswith(f"bytes {a}-")
                with tmp.open("ab") as f:
                    while block:=r.read(65536):f.write(block)
            print(i,tmp.stat().st_size,flush=True)
        except Exception as e: print(i,type(e).__name__,flush=True)
    if tmp.exists() and tmp.stat().st_size==end-i:tmp.replace(path)
parts=list(range(start,n,30000000))
with cf.ThreadPoolExecutor(4) as pool:list(pool.map(download,parts))
with open('verified_clip.bin','wb') as f:
    f.write(head)
    for i in parts:f.write((dest/str(i)).read_bytes())
assert hashlib.file_digest(open('verified_clip.bin','rb'),'sha256').hexdigest()==expected
print('verified')
