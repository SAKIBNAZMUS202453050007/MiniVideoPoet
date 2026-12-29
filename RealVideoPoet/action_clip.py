import os
os.environ['HF_HUB_OFFLINE']='1'
exec(open('clip_score.py',encoding='utf-8-sig').read().split('with torch.inference_mode():')[0])
o=Path('ActionHoldout')
novel=[s.replace('|',' ') for s in json.loads((o/'novel.json').read_text())]
with torch.inference_mode():
 out=[]
 for frames in np.load(o/'generated.npy'):
  z=[]
  for batch in np.array_split(frames[:,[0,4,8,11]].reshape(-1,64,64,3),18):
   pix=proc(images=[Image.fromarray(x) for x in batch],return_tensors='pt')['pixel_values'].to(device)
   z.append(normalize(net.visual_projection(net.vision_model(pixel_values=pix).pooler_output)))
  images=torch.cat(z).reshape(63,4,-1).mean(1)
  measures=[]
  for ix,p in [(np.where(np.arange(54)%6!=0)[0],[s for i,s in enumerate(labels) if i%6]),(np.arange(0,54,6),labels[::6]),(np.arange(54,63),novel)]:
   txt=normalize(net.text_projection(net.text_model(**tok(p,padding=True,return_tensors='pt').to(device)).pooler_output))
   S=images[ix]@txt.T
   measures.append([S.diagonal().mean().item(),S.roll(1,1).diagonal().mean().item()])
  out.append(measures)
 np.save(o/'clip.npy',out);print(np.mean(out,0))
