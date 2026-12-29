import json,re
from pathlib import Path
n=json.load(open('Studio_Trio.ipynb'))
a,b,c=n['cells']
a['source']=['# Golden hour | Text to video\nWan 2.2 TI2V 5B, dual T4 and Internet. No input image. The native 1280 by 736 video is cropped to 720p.']
s=''.join(b['source'])
b['source']=s[s.index('# Wan HD'):].splitlines(True)
w=''.join(c['source']).replace('WanImageToVideoPipeline','WanPipeline').replace('Image-conditioned Studio trio','Text only').replace('Trio.mp4','GoldenHour.mp4').replace('trio.pt','sail.pt').replace('walk_latent','sail_latent')
w=w[:w.index(' from PIL')]+w[w.index(' p.vae.enable_tiling'):]
w=w.replace('image=ref,','')
w=re.sub("prompt='.*'", "prompt='Photorealistic cinematic wide shot of a single ivory sailing yacht gliding gently from right to left across the calm open sea at golden hour. Two taut triangular sails entirely in frame, slender dark blue hull, fine rigging and a soft white wake. The low sun at left casts a shimmering path of warm golden reflections over small realistic blue ripples. Distant lavender hills, delicate peach clouds. Stable horizon, locked camera, natural exposure, crisp focus, intricate detail, peaceful slow movement.'",w)
w=re.sub("negative='.*'", "negative='illustration, cartoon, text, watermark, collage, blurry, foggy, overexposed, warped hull, extra boats, duplicate mast, flicker, sudden cuts, camera shake, zoom, cropped sail'",w)
c['source']=w.splitlines(True)
for cell in [b,c]:
 cell.update(outputs=[],execution_count=None)
 compile(''.join(cell['source']),'cell','exec')
compile(w.split('"""')[1],'worker','exec')
assert 'image=' not in w and 'base64' not in str(n)
Path('GoldenHour.ipynb').write_text(json.dumps(n))
