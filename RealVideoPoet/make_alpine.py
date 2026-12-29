import json,io,base64,re
from PIL import Image
n=json.load(open("KobeWalk.ipynb"))
a,b,c=n["cells"]
a["source"]=["# Alpine gallop | Image to video\nTwo T4 GPUs and Internet. Run all cells. Wan 2.2 TI2V 5B. 61 frames at 12 fps."]
buf=io.BytesIO()
Image.open("Alpine.png").convert("RGB").save(buf,"JPEG",quality=94)
s="".join(b["source"])
s=s[:s.index('"""')+3]+base64.b64encode(buf.getvalue()).decode()+s[s.index('"""',s.index('"""')+3):]
b["source"]=s.replace("KobeWalk","Alpine").splitlines(True)
s="".join(c["source"]).replace("KobeWalk","Alpine").replace("Kobe walk","Alpine gallop").replace("kobewalk","alpine")
s=re.sub("prompt='.*'","prompt='A single white horse gallops powerfully to the right across a grassy alpine meadow. Continuous smooth side tracking shot following the entire horse at its speed. Its hind legs push off, forelegs reach and land, hooves gather then extend in successive natural galloping strides. White mane and tail stream in the wind. The horse stays in full profile as wildflowers pass quickly and distant mountains drift slowly behind. Stable framing, crisp sunlight, realistic wildlife film.'",s)
s=re.sub("negative='.*'","negative='static image, extra legs, merged legs, sliding, distorted hooves, rider, saddle, duplicate horse, cropped head, cropped feet, blurry, flicker, jitter, zoom, text, watermark'",s)
c["source"]=s.splitlines(True)
for x in [b,c]:compile("".join(x["source"]),"cell","exec")
compile(s.split('"""')[1],"worker","exec")
json.dump(n,open("Alpine.ipynb","w"))
