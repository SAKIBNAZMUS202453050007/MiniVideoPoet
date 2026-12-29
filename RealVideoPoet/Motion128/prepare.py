import json
from pathlib import Path
read=lambda n:Path(n+'128.py').read_text(encoding='utf-8-sig')
parts=[read(n) for n in ['data','train','eval']]
for s in parts:compile(s,'cell','exec')
cells=[dict(cell_type='markdown',metadata={},source=['# MiniVideoPoet | Motion128\nTwo-frame conditioned forecasting on MSVD. Compare a 16 by 16 quantized motion grid and a Transformer against repeating the last input. The output uses the last image as a detail reference.'])]
for s in parts:cells.append(dict(cell_type='code',metadata={},source=s.splitlines(True),outputs=[],execution_count=None))
Path('Motion128.ipynb').write_text(json.dumps(dict(nbformat=4,nbformat_minor=4,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),cells=cells)))
exec(parts[0].split('def paths')[0])
data=torch.randint(0,256,(20,12,3,128,128),dtype=torch.uint8,device=device);nv=4
Path('smoke').mkdir(exist_ok=True)
import os
os.chdir('smoke')
exec(parts[1].replace('steps=2000','steps=2'))
