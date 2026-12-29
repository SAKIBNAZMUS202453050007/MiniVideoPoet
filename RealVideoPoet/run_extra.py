import time,subprocess,sys,os
from pathlib import Path
for i in range(180):
 if Path('lstm.json').exists():break
 time.sleep(2)
else:raise RuntimeError("Training timeout")
os.environ['HF_HUB_OFFLINE']='1'
for file in ['evaluate_extra.py','clip_extra.py','measure_extra.py']:
 print(file,flush=True)
 subprocess.run([sys.executable,'-u',file],check=True)
