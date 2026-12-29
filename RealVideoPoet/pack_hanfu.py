import ast,json
from pathlib import Path
n=json.loads(Path('HanfuGarden_SingleT4.ipynb').read_text())
setup,first,second,style=[''.join(c['source']) for c in n['cells'][1:]]
worker=ast.literal_eval(ast.parse(first).body[0].value)
assert worker.startswith('\n')
worker=worker.replace('if prompt.strip():',"if not os.path.exists('/content/wan_temp/hanfu814.pt'):").replace('alpine.pt','hanfu814.pt')
worker=worker.replace("torch.save(z.cpu(),'/content/wan_temp/walk_latent.pt')","torch.save(z.cpu(),f'/content/wan_temp/hanfu{k}.pt')")
worker=worker.replace("del p.transformer","p.transformer=None\n gc.collect()")
compile(worker,'worker','exec')
setup=setup.replace('max_workers=5','max_workers=3').replace('wenv=dict(os.environ,',"wenv=dict(os.environ,USE_TF='0',USE_FLAX='0',")
src=setup+'\nworker='+repr(worker)+'''
import cv2 as cv
def valid(file,count):
    cap=cv.VideoCapture(file)
    ok=cap.isOpened() and cap.get(7)==count and cap.get(5)==12 and cap.get(3)==1280 and cap.get(4)==720
    cap.release()
    return ok
for k in range(2):
    if not valid(f'Garden{k}.mp4',61) or (k==0 and not Path('GardenAnchor.png').exists()):
        print('Generating segment',k,flush=True)
        wanrun(f'k={k}'+worker)
    assert valid(f'Garden{k}.mp4',61)
'''+'\n'.join(l for l in (second+'\n'+style).splitlines() if not l.startswith(('wanrun(','display(')))+'''
import zipfile
with zipfile.ZipFile('HanfuOutputs.zip','w') as z:
    for name in ['Garden0.mp4','Garden1.mp4','Garden10.mp4','Garden_Watercolor.mp4','GardenAnchor.png']:
        z.write(name)
print('HanfuOutputs.zip ready')
'''
compile(src,'script','exec')
Path('HanfuT4.py').write_text(src,encoding='utf8')
