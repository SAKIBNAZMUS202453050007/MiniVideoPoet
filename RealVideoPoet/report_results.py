from docx import Document
from docx.shared import Pt,Inches,RGBColor
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json,cv2
from tempfile import TemporaryDirectory
root=Path('Kaggle_output')
stats=json.loads(Path('alpine_metrics.json').read_text())
doc=Document('Research_Report.docx')
def page(s):
    doc.add_page_break()
    doc.add_heading(s,1)
def p(s):
    a=doc.add_paragraph(s);a.paragraph_format.space_after=Pt(6)
def fig(path,label):
    doc.add_picture(str(path),width=Inches(6.42))
    a=doc.add_paragraph();r=a.add_run(label);r.font.size=Pt(10);r.font.color.rgb=RGBColor.from_string('22526A')
def pair(filenames,times,labels):
    im=Image.new('RGB',(1440,449),'#142e43')
    d=ImageDraw.Draw(im)
    for j,(name,i,l) in enumerate(zip(filenames,times,labels)):
        v=cv2.VideoCapture(str(root/(name+'.mp4')));v.set(1,i);ok,f=v.read();assert ok;v.release()
        im.paste(Image.fromarray(f[:,:,::-1]).resize((720,405),Image.Resampling.LANCZOS),(720*j,0))
        d.text((720*j+16,411),l,font=ImageFont.truetype('C:/Windows/Fonts/calibrib.ttf',25),fill='white')
    return im
def add():
    if any(a.text=='Visual results from Kaggle' for a in doc.paragraphs):return
    page('Visual results from Kaggle')
    p('The following demonstrations use pretrained Wan 2.2 TI2V 5B. They are separate from the four locally trained decoders. All frames below come from the exported videos.')
    for k,(names,times,labels,caption) in enumerate([
    (['NightWalk_HD','KobeWalk'],[24,30],['Text prompt only','Reference image and prompt'],'Figure 4. The closer image-conditioned shot shows more facial detail. Framing and prompts differ, so this comparison cannot isolate the effect of image conditioning.'),
    (['Alpine','Alpine'],[0,48],['First frame','Four seconds later'],'Figure 5. A generated reference image guides the horse across the hillside. Some strides overlap in profile. The clip contains 61 frames at 12 fps, or 5.08 seconds of slow-motion playback.'),
    (['Alpine','Alpine_Watercolor'],[12,12],['Original frame','Watercolour treatment'],'Figure 6. Mean-shift smoothing and contour shading simplify the landscape. Optical flow aligns the previous stylized frame to reduce flicker. This filter requires no extra training.')]):
        path=Path(tmp)/f'pair{k}.jpg';pair(names,times,labels).save(path,quality=96);fig(path,caption)
    p('Model checkpoint • huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers')
    page('Repair, prediction and sound')
    p('Each experiment uses the same 1280 × 720 Alpine clip. The repair method sees adjacent frames on both sides. The prediction model sees only past frames.')
    doc.add_heading('Video inpainting',2)
    fig(root/'Repair.jpg','Figure 7. The same crop before and after repair, with the original for comparison.')
    a,b,c=stats['masked_psnr_black_telea_temporal']
    p(f'We hid a 130 × 100 pixel patch in 30 alternating frames. Averaging the adjacent intact frames yielded {c:.2f} dB mean PSNR inside the mask, versus {b:.2f} dB for spatial Telea inpainting. We measured before compression. This test covers isolated gaps on the torso, where motion is limited.')
    doc.add_heading('Video extension',2)
    fig(root/'Forecast.jpg','Figure 8. A held-out test compares a five-frame prediction with the actual last frame.')
    a,b=stats['heldout_psnr_static_neural']
    p(f'The motion network used frames 55 and 56 to predict frames 57–61. Mean full-frame PSNR was {b:.2f} dB, close to repeating frame 56 ({a:.2f} dB). In a separate export, it used frames 60 and 61 to append five estimated frames, extending playback to 5.50 seconds. Motion is limited in the added segment.')
    doc.add_heading('Video to audio',2)
    fig(root/'Audio.png','Figure 9. Orange lines mark motion cues over the synthesized audio waveform.')
    p('Changes in the lower part of the frame triggered seven short, damped pulses with a noise component. Grass and camera movement can also trigger sound. This procedural baseline does not infer verified hoof contacts or reconstruct recorded audio.')
    page('Four-model evaluation summary')
    p('All four local checkpoints have logs for 1,500 steps. The table combines saved validation and generation metrics. Each score answers a different question.')
    tb=doc.add_table(rows=0,cols=4);tb.style='Light Shading Accent 1'
    rows=[['Decoder','Token accuracy','R3D distance','CLIP cosine']]
    for k,n in zip(['gpt','llama','multimodal','videopoet'],['GPT-style','Llama-style','Multimodal','VideoPoet-style']):
        a,b,c=stats[k];rows.append([n,f'{a:.2%}',f'{b:.2f}',f'{c:.4f}'])
    for row in rows:
        for cell,t in zip(tb.add_row().cells,row):cell.text=t
    p('Table 4. Higher accuracy and cosine similarity are preferable. Lower R3D distance is preferable.')
    doc.add_heading('Which model performed best?',2)
    p('The Llama-style model led next-token accuracy on 1,906 UCF validation clips. It also had the highest CLIP cosine among generated samples. The GPT-style decoder produced the lowest R3D feature distance despite its lower token accuracy.')
    p('Token accuracy uses the true preceding tokens. During generation, errors can accumulate as the model consumes its own predictions. This distinction helps explain why ranking by teacher-forced accuracy alone can mislead.')
    doc.add_heading('Limits of the comparison',2)
    p('The generation evaluation used 54 action classes. The four CLIP means span only 0.0067, and all are below the real-video mean of 0.3047. Without repeated seeds or uncertainty intervals, these small differences do not establish a reliable improvement in prompt alignment.')
    p('The Kaggle examples illustrate separate capabilities. Their higher resolution cannot be attributed to the four experimental decoders.')
    doc.add_heading('Reproduction',2)
    p('Open Gallery.html to compare the clips. Alpine.ipynb generates the horse video. Run alpine_style.py and alpine_tasks.py in that order to recreate the treatment, diagnostic frames, audio and metrics. The source scores are in video_metrics.json, clip_scores.json and the four decoder logs.')
    doc.save('Research_Report.docx')
with TemporaryDirectory() as tmp:add()

doc=Document('Research_Report.docx')
if not any(a.text=='First text-to-video run in Colab' for a in doc.paragraphs):
    page('First text-to-video run in Colab')
    p('A text prompt described a drone flight above a turquoise mountain lake at sunrise. The pretrained CogVideoX-2B pipeline generated the scene without a reference image. This experiment used a separate Colab notebook from the LTX-Video example on page 5.')
    doc.add_picture('Kaggle_output/Colab_run.png',width=Inches(3.6))
    doc.paragraphs[-1].alignment=1
    p('Figure 10. The original Colab output shows all 20 inference steps completed and the saved video preview.')
    fig(root/'Colab_frames.jpg','Figure 11. Frames 1, 5 and 9 from the embedded MP4, shown in chronological order.')
    doc.add_heading('Run settings and interpretation',2)
    p('The clip contains nine frames at 512 × 320 pixels and 8 fps, giving 1.125 seconds of playback. The generation cell used guidance 6.0 and seed 2028.')
    p('The lake, mountain silhouettes and warm light match the prompt. The bright sky loses detail, and the clip is too short to assess sustained camera motion. This run verifies the text-to-video pipeline and is excluded from the four-model scores.')
    p('Source • MiniVideoPoet_Colab_FIXED (1).ipynb. The project includes the generation cell and saved output in Colab_Lake.ipynb.')
    doc.save('Research_Report.docx')

doc=Document('Research_Report.docx')
if not any(a.text=='Longer lake sequences' for a in doc.paragraphs):
    page('Longer lake sequences')
    p('Three independent text-to-video runs used the same pretrained CogVideoX-2B pipeline at 8 fps. The first revision increased both resolution and duration. The next revision kept the larger frame size and generated 32 additional frames per clip.')
    tb=doc.add_table(rows=0,cols=5);tb.style='Light Shading Accent 1'
    for row in [['Run','Pixels','Frames','Steps','Duration'],['Initial','512 × 320','9','20','1.125 s'],['Higher detail','720 × 480','17','25','2.125 s'],['Longer shot','720 × 480','49','25','6.125 s']]:
        for cell,t in zip(tb.add_row().cells,row):cell.text=t
    p('Table 5. Playback duration equals the number of decoded frames divided by eight.')
    doc.add_heading('Higher resolution',2)
    fig(root/'Colab_Lake_2s_strip.jpg','Figure 12. Frames 1, 9 and 17. The reflection of the sunlit peaks separates the turquoise lake from the dark slopes.')
    doc.add_heading('Longer camera movement',2)
    fig(root/'MiniVideoPoet_Long_6sec_strip.jpg','Figure 13. Frames 1, 25 and 49. The longer prompt requests continuous forward motion above the water toward the mist.')
    p('The longer generation adds four seconds of playback. The progress bars show 2 min 4 s and 10 min 43 s for the two 25-step runs. These are observed sampling times, excluding setup and export.')
    p('The prompts also changed. These runs demonstrate increased duration and resolution, but cannot establish a gain from retraining or isolate the effect of frame count on visual quality. The six-second shot was generated directly from text.')
    doc.save('Research_Report.docx')

doc=Document('Research_Report.docx')
if not any(a.text=='Colab setup and model loading' for a in doc.paragraphs):
    page('Colab setup and model loading')
    p('The three lake experiments on pages 10 and 11 used the pretrained THUDM/CogVideoX-2b checkpoint on a Tesla T4. The saved Colab notebook records two distinct stages before generation.')
    doc.add_heading('Downloading the checkpoint',2)
    fig(root/'Colab_setup.png','Figure 14. The Colab download log shows 19 of 19 files retrieved in 4 min 56 s. The missing HF_TOKEN warning did not prevent this download.')
    p('The download cell used four workers and stored the snapshot in /content/hf_cache. The files include weights for the text encoder, video transformer and variational autoencoder (VAE), along with tokenizer and scheduler settings.')
    doc.add_heading('Loading the pipeline',2)
    p('The next cell located the cached files and loaded CogVideoXPipeline in float16 precision. The notebook output confirms successful loading and identifies the GPU as a Tesla T4.')
    p('Sequential CPU offloading moved model components between system memory and the GPU. VAE slicing and tiling reduced peak memory requirements. These settings support inference with existing weights. The four local training runs are evaluated separately on page 9.')
    p('Colab_Lake.ipynb includes both setup cells and the three generation cells with their original video outputs.')
    doc.save('Research_Report.docx')
