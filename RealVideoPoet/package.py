import zipfile
from pathlib import Path
keep=['Alpine.png','KobeWalk.png','City_results.md','before_after.jpg','requirements.txt','README.md','StartStudio.cmd','Architecture.svg','comparison.png','kayaking.png','loss.png','pedestrians.avi']
for ext in ['py','json','ipynb','html','pt','npy','npz','docx','pdf']:
    keep.extend(p.name for p in Path('.').glob('*.'+ext) if p.name!='resume.py')
with zipfile.ZipFile('../VideoPoet_Final.zip','w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for n in sorted(set(keep)):
        z.write(n)
    for d in ['examples','samples','Kaggle_output']:
        for p in Path(d).glob('*'):
            if p.stem not in ("Tokyo","DragonDance") and len(p.stem)!=32 and p.is_file():z.write(p)
with zipfile.ZipFile('../VideoPoet_Final.zip') as z:
    assert z.testzip() is None
    print(len(z.namelist()),'verified')


