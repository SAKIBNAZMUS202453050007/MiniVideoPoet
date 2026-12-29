import json,base64,io,textwrap,re
from PIL import Image
n=json.load(open('NightWalk_Kaggle.ipynb',encoding='utf8'))
a,b,c=n['cells']
a['source']=['# Kobe night walk | Image to video\nWan 2.2 TI2V 5B. Select two T4 GPUs and enable Internet. Run both cells. 61 generated frames played at 12 fps for slow motion.']
buf=io.BytesIO()
Image.open('KobeWalk.png').convert('RGB').save(buf,'JPEG',quality=96,subsampling=0)
payload=base64.b64encode(buf.getvalue()).decode()
s=''.join(c['source']).replace('WanPipeline','WanImageToVideoPipeline').replace('NightWalk_HD','KobeWalk').replace('walk.pt','kobewalk.pt')
s=re.sub("prompt='.*'", """prompt='Continuous realistic tracking shot. Two adult friends in Kobe walk toward the camera at a lively steady pace. The camera moves backwards at their walking speed keeping both faces in sharp focus and the same size. Gentle alternating arm swing and natural shoulder motion. Their expressions stay relaxed with subtle smiles, eyes looking straight ahead, mouths closed. A breeze gently moves loose strands of hair. Shop windows and illuminated trees move past behind them. Warm even light on both faces, realistic skin and sharp detail.'""",s)
s=s.replace("p.vae.float().to('cuda:1')","""p.vae.float().to('cuda:1')
 from PIL import Image,ImageOps
 ref=ImageOps.pad(Image.open('KobeWalk.jpg').convert('RGB'),(1280,736),color=(22,22,22))
 assert p.config.expand_timesteps
 old_encode=p.vae.encode
 def encode(x,*args,**kwargs):
    result=old_encode(x.to('cuda:1'),*args,**kwargs)
    result.latent_dist.mean=result.latent_dist.mean.to('cuda:0')
    result.latent_dist.std=result.latent_dist.std.to('cuda:0')
    return result
 p.vae.encode=encode""")
s=s.replace('z=p(prompt_embeds','z=p(image=ref,prompt_embeds').replace('num_frames=49','num_frames=61').replace('==49','==61').replace('fps=24','fps=12').replace('num_inference_steps=30','num_inference_steps=26')
s=s.replace("print('Wan decoding')","print('Wan decoding')\n del p.transformer\n torch.cuda.empty_cache()")
s=s.replace('# Wan native HD waterfront walk','# Image-conditioned Kobe walk')
c['source']=s.splitlines(True)
b['source']=('import base64\nfrom pathlib import Path\nPath("KobeWalk.jpg").write_bytes(base64.b64decode("""\n'+'\n'.join(textwrap.wrap(payload,120,break_on_hyphens=False))+'\n"""))\n'+''.join(b['source'])).splitlines(True)
for x in [b,c]:compile(''.join(x['source']),'cell','exec')
compile(s.split('"""')[1],'worker','exec')
json.dump(n,open('KobeWalk.ipynb','w'))
print(len(payload))
