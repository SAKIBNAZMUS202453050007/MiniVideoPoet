from pathlib import Path
import json
def alpine_section():
    if not Path('Kaggle_output/Alpine_Watercolor.mp4').exists():return ''
    cards=[]
    for name,title in [('Alpine','Image to video'),('Alpine_Watercolor','Watercolour treatment')]:
        src='Kaggle_output/'+name
        cards.append(f'<figure style="margin:0"><video controls muted playsinline preload="metadata" poster="{src}.jpg" style="width:100%;border-radius:10px" src="{src}.mp4"></video><h3>{title}</h3><a download href="{src}.mp4">Download MP4</a></figure>')
    return ('<h2>Alpine gallop</h2><p>61 frames · 1280 × 720 · 12 fps · 5.08 seconds</p>'
            '<p>Wan 2.2 TI2V 5B generated the motion from a single reference image. The second clip applies a watercolour filter with optical flow to reduce flicker.</p>'
            '<section id="alpine-pair" style="grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr))">'
            +''.join(cards)+'''</section><button type="button" onclick="for(const v of document.querySelectorAll('#alpine-pair video')){v.currentTime=0;v.play()}">Play both from start</button> · <a href="Kaggle_output/Alpine_compare.jpg">Compare six frames</a>''')
def city_section():
    rows=[]
    for name,title,caption in [('HarborNight','01 &nbsp; Text to video','CogVideoX-2B · A written prompt describes a quiet Japanese waterfront. No reference video was supplied.'),('HarborMotion','02 &nbsp; Image to video','Stable Video Diffusion · Only the first frame of the generated scene was provided, cropped to 16:9.')]:
        path='Kaggle_output/'+name+'.mp4'
        if not Path(path).exists():continue
        meta=json.loads(Path('harbor_metrics.json').read_text())[name+'.mp4']
        rows.append(f'<figure><video controls playsinline preload="metadata" poster="Kaggle_output/{name}.jpg" style="width:100%;border-radius:10px" src="{path}"></video><h3>{title}</h3><p>{caption}</p><small>{meta["width"]} × {meta["height"]} · {meta["frames"]} frames · {meta["fps"]:g} fps</small> · <a download href="{path}">MP4</a></figure>')
        if name=='HarborMotion':
            rows[-1]=rows[-1].replace('</figure>', ' · <a href="Kaggle_output/HarborInput.png">Input frame</a></figure>')
        hd=path.replace('.mp4','_RealESRGAN_1080p.mp4')
        if Path(hd).exists():
            rows[-1]=rows[-1].replace('</figure>',f' · <a download href="{hd}">1080p upscale</a></figure>')
    if Path('Kaggle_output/NightWalk_HD.json').is_file():
        rows.insert(0, '<figure style="grid-column:1/-1"><video controls playsinline preload="metadata" poster="Kaggle_output/NightWalk_HD.jpg" style="width:100%;border-radius:10px" src="Kaggle_output/NightWalk_HD.mp4"></video><h3>Night walk · Text to video</h3><p>Pretrained Wan 2.2 TI2V 5B · 1280 × 720 · 24 fps · 49 frames</p><a download href="Kaggle_output/NightWalk_HD.mp4">Download HD video</a></figure>')
        hd_walk='Kaggle_output/NightWalk_HD_RealESRGAN_1080p'
        if Path(hd_walk+'.jpg').exists() and Path(hd_walk+'.mp4').exists():
            rows[0]=rows[0].replace('NightWalk_HD.jpg','NightWalk_HD_RealESRGAN_1080p.jpg').replace('src="Kaggle_output/NightWalk_HD.mp4"',f'src="{hd_walk}.mp4"').replace('Download HD video','Original 720p').replace('</figure>',f' · <a download href="{hd_walk}.mp4">1080p Real-ESRGAN upscale</a></figure>')
    if Path('Kaggle_output/KobeWalk.jpg').is_file():
        rows.insert(0,'<figure style="grid-column:1/-1"><video controls playsinline preload="metadata" poster="Kaggle_output/KobeWalk.jpg" style="width:100%;border-radius:10px" src="Kaggle_output/KobeWalk.mp4"></video><h3>Kobe night walk · Image to video</h3><p>Wan 2.2 TI2V 5B · AI-generated reference · 1280 × 720 · 61 frames at 12 fps · Slow motion</p><a download href="Kaggle_output/KobeWalk.mp4">Download MP4</a></figure>')
    if not rows:return alpine_section()
    return colab_section()+alpine_section()+tasks_section()+'<h2>Blue hour at the harbor</h2><p>Pretrained inference on Kaggle. These short clips use separate pretrained models. The local controls run the small research models.</p><section style="grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr))">'+''.join(rows)+'</section>'


def tasks_section():
    cards=[]
    for stem,poster,title,desc in [
        ('Restored','Alpine','Inpainting','Adjacent frames fill a missing patch in 30 frames.'),
        ('Extended','Alpine','Extension','Five predicted frames follow the original 61.'),
        ('Foley','Alpine','Video to audio','Seven motion cues trigger synthetic impacts. Turn on sound.')]:
        src='Kaggle_output/'+stem+'.mp4'
        if Path(src).exists():
            cards.append(f'<figure style="margin:0"><video controls playsinline preload="metadata" poster="Kaggle_output/{poster}.jpg" style="width:100%" src="{src}"></video><h3>{title}</h3><p>{desc}</p><a download href="{src}">Download MP4</a></figure>')
    return '<h2>Repair, prediction and sound</h2><section style="grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr))">' + ''.join(cards) + '</section><a href="Kaggle_output/Repair.jpg">Repair comparison</a> · <a href="Kaggle_output/Forecast.jpg">Forecast comparison</a>' if cards else ''

def colab_section():
    cards=[]
    for name,info in [('MiniVideoPoet_First_Video','1.125 s · 512 × 320 · 9 frames · 20 steps'),('Colab_Lake_2s','2.125 s · 720 × 480 · 17 frames · 25 steps'),('MiniVideoPoet_Long_6sec','6.125 s · 720 × 480 · 49 frames · 25 steps')]:
        src='Kaggle_output/'+name
        cards.append(f'<figure style="margin:0"><video controls playsinline preload="metadata" width="100%" poster="{src}.jpg" src="{src}.mp4"></video><p>{info}</p><a download href="{src}.mp4">Original MP4</a></figure>')
    return '<h2>Text to video · Google Colab</h2><p>CogVideoX-2B · Three independent lake generations at 8 fps</p><section style="grid-template-columns:repeat(auto-fit,minmax(min(100%,260px),1fr))">'+''.join(cards)+'</section>'
