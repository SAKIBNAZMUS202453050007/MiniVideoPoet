import json,ast,re
from pathlib import Path
for name in ['GoldenHour','HanfuGarden','Chain/AlpineNext']:
    n=json.loads(Path(name+'.ipynb').read_text())
    n['metadata']={'accelerator':'GPU','colab':{'gpuType':'T4'},'kernelspec':{'name':'python3','display_name':'Python 3'}}
    cells=n['cells']
    cells[0]['source']=['# '+Path(name).name+' | Colab single GPU test\nWan 2.2, 61 frames per pass. Start with a fresh T4. The CPU encodes text. The transformer and tiled decoder take turns on one GPU. High host RAM may be needed. Save outputs before disconnecting.']
    for c in cells[1:]:
        s=''.join(c['source']).replace('/kaggle/working','/content').replace('/kaggle/temp','/content/wan_temp').replace('device_count() >= 2','device_count() >= 1').replace('Select GPU T4 x2 in Kaggle settings','Select a Colab GPU')
        c.update(outputs=[],execution_count=None)
        if c is cells[2]:
            a=ast.parse(s).body[0]
            key=a.targets[0].id
            w=ast.literal_eval(a.value)
            w=w.replace('cuda:1','cuda:0').replace("p.vae.float().to('cuda:0')","p.vae.float().cpu()")
            if 'image=ref' in w:
                w=w.replace("old_encode(x.to('cuda:0')","old_encode(x.float().cpu()")
            w=w.replace('del p.transformer','del p.transformer').replace("z=z.float().to('cuda:0')","p.vae.to('cuda:0'); z=z.float().to('cuda:0')")
            assert "p.vae.to('cuda:0')" in w and 'cuda:1' not in w
            compile(w,'worker','exec')
            s=key+'='+repr(w)+'\n'+'\n'.join(s.splitlines()[a.end_lineno:])
        compile(s,'cell','exec')
        c['source']=s.splitlines(True)
    out=Path(Path(name).name+'_SingleT4.ipynb')
    out.write_text(json.dumps(n))
    print(out,len(cells))
