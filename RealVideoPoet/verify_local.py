import numpy as np,json,csv,cv2,re
from pathlib import Path
root=Path('Confusion_Matrices')
rows=json.load(open('Model_Graphs/results.json'))['rows']
for k,r in zip(['gpt','llama','multimodal','videopoet'],csv.DictReader(open(root/'accuracy.csv'))):
 x=np.loadtxt(root/(k+'_512.csv'),delimiter=',',skiprows=1,dtype=int)[:,1:]
 assert x.shape==(512,512) and x.sum()==int(r['tokens']) and x.trace()==int(r['correct'])
 assert abs(x.trace()/x.sum()-float(r['accuracy']))<1e-7
 assert rows[k]['steps']==1500 and np.isfinite(rows[k]['times']).all()
 print(k,round(x.trace()/x.sum(),4))
for path in ['Experiments.html','Sharp/index.html','Chain/index.html']:
 p=Path(path)
 print(path,[s for s in re.findall('(?:src|href)="(.*?)"',p.read_text(encoding='utf8')) if not (p.parent/s).exists()])
for p in Path('Separate_Graphs').glob('*.png'):assert cv2.imread(str(p)) is not None
