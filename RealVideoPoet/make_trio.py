import json,io,base64,re
from PIL import Image
n=json.load(open('KobeWalk.ipynb'))
a,b,c=n['cells']
a['source']=['# Studio trio | Piano, violin and acoustic guitar\nWan 2.2 TI2V 5B on dual T4. The input is a still and text. The separate music track is aligned after rendering.']
buf=io.BytesIO()
Image.open('Trio.png').convert('RGB').save(buf,'JPEG',quality=96,subsampling=0)
s=''.join(b['source'])
s=s[:s.index('"""')+3]+base64.b64encode(buf.getvalue()).decode()+s[s.index('"""',s.index('"""')+3):]
b['source']=s.replace('KobeWalk','Trio').splitlines(True)
s=''.join(c['source']).replace('KobeWalk','Trio').replace('Kobe walk','Studio trio').replace('kobewalk','trio').replace('fps=12','fps=15')
s=re.sub("prompt='.*'","prompt='Locked off wide shot of three skilled musicians performing an instrumental piece together in a bright wood studio, a steady two beats per second. All three play actively throughout. On the left the seated pianist moves both hands on the keyboard, fingers pressing keys rhythmically. In the center the standing violinist smoothly draws the bow back and forth across the strings with his right arm, left fingers moving subtly on the violin neck. On the right the seated guitarist repeatedly strums down and up over the soundhole with her right hand while her left fingers form chords. Their bodies sway slightly to the music. Keep all three faces, hands, and instruments in view in their original positions. Crisp detailed realistic live concert footage, steady lighting, fixed composition, sharp focus.'",s)
s=re.sub("negative='.*'","negative='zoom, camera motion, cuts, cropping, disappearing instruments, extra people, extra fingers, deformed hands, duplicate bow, static, blurred faces, text, singing, talking, subtitles'",s)
c['source']=s.splitlines(True)
for x in [b,c]:compile(''.join(x['source']),'cell','exec')
compile(s.split('"""')[1],'worker','exec')
json.dump(n,open('Studio_Trio.ipynb','w'))
print(len(buf.getvalue()))
