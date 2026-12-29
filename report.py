"""Build a portable report with embedded samples. Requires only Python."""
import base64, json, html
from pathlib import Path
from statistics import mean

root = Path("runs")
def read(name):
    return json.loads((root/name).read_text())

def gif(path):
    return "data:image/gif;base64," + base64.b64encode((root/path).read_bytes()).decode()

models = read("metrics.json")
tasks = dict(t2v="Text to video",uncond="Unconditional",i2v="Visual prefix",future="Continuation")
def score(row):
    return mean(row[t]["accuracy"] for t in tasks)

ranking = sorted(models,key=lambda k:score(models[k]),reverse=True)
def title(key):
    return "Transformer" if key=="transformer" else key.upper()

best = ranking[0]
vq = min(read("shared/tokenizer_metrics.json"),key=lambda x:x["val_l1"])
captions = " &nbsp; / &nbsp; ".join(html.escape(x["caption"]) for x in read("prompts.json")["prompts"])
page = f"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Mini-VideoPoet | Model comparison</title>
<style>
body{{background:#f6f6f1;color:#172a32;font:16px/1.6 system-ui;margin:auto;max-width:940px;padding:4vw}}
h1{{font-size:clamp(36px,6vw,72px);letter-spacing:-.06em;line-height:1;margin:16px 0}}
h2{{margin-top:40px;letter-spacing:-.03em}} small,strong{{color:#006958}}
table{{border-collapse:collapse;width:100%;text-align:right;font-variant-numeric:tabular-nums}}
td,th{{padding:12px 8px;border-bottom:1px solid #cad4d1}}tr>:first-child{{text-align:left}}
section{{overflow:auto}}tbody tr:first-child{{background:#d9ede6}}
button{{border:1px solid #147762;border-radius:30px;padding:10px 16px;margin:3px;cursor:pointer;background:transparent;color:#125748}}
button.active{{background:#125748;color:white}}img{{width:100%;display:block;border-radius:8px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(350px,100%),1fr));gap:16px}}
figure{{margin:0}}figcaption{{font-weight:600;margin-bottom:5px}}
</style>
<small>VIDEO GENERATION &nbsp; / &nbsp; EXPERIMENT 01</small>
<h1>Mini-VideoPoet</h1>
<p>Four decoders learned to predict the next visual token from 960 short clips.
<strong>{title(best)} led with {score(models[best]):.1%} mean accuracy</strong> across four tasks on 96 validation clips.</p>
<h2>Generated clips</h2>
<div>""" + "".join(f'<button onclick="selectTask(this,\'{t}\')">{label}</button>' for t,label in tasks.items()) + """</div>
<p id=hint></p><div class=grid>"""
for key in ranking:
    page += f'<figure><figcaption>{title(key)}</figcaption><img id="{key}" alt="{title(key)} samples"></figure>'
media = {m:{t:gif(f"{m}/{t}.gif") for t in tasks} for m in models}
page += f"""</div><script>
const media={json.dumps(media)};
const notes={{t2v:{json.dumps(captions).replace('</','<\\/')},uncond:"Four independent draws per model.",i2v:"One latent time step supplied per clip.",future:"Two latent time steps supplied per clip."}};
function selectTask(b,t){{
document.querySelectorAll('button').forEach(el=>el.classList.toggle('active',el===b));
for(const m of Object.keys(media)) document.getElementById(m).src=media[m][t];
document.getElementById('hint').innerHTML=notes[t];}}
document.querySelector('button').click();
</script>
<h2>Validation accuracy</h2><section><table><thead><tr><th>Decoder</th><th>Parameters</th>""" 
page += "".join(f"<th>{x}</th>" for x in tasks.values())+"<th>Mean</th></tr></thead><tbody>"
for key in ranking:
    row=models[key]
    page += f"<tr><td>{title(key)}</td><td>{row['parameters']:,}</td>"
    page += "".join(f"<td>{row[t]['accuracy']:.2%}</td>" for t in tasks)+f"<td><b>{score(row):.2%}</b></td></tr>"
page += """</tbody></table></section>
<p>Each prediction uses the true preceding tokens. Scores exclude the supplied prefix and end marker. The mean weights each task equally. These scores measure next-token prediction. They cannot establish visual realism or prompt fidelity.</p>
<h2>Do captions help?</h2>
<p>Lower negative log likelihood is better. Rotating captions by 24 examples pairs each clip with text from another dataset. A positive gap favors the original caption.</p>
<section><table><thead><tr><th>Decoder</th><th>Original</th><th>Rotated</th><th>Gap (nats/token)</th></tr></thead><tbody>"""
for key in ranking:
    row=models[key]["t2v"]
    a,b=row["nll"],row["rotated_caption_nll"]
    page+=f"<tr><td>{title(key)}</td><td>{a:.4f}</td><td>{b:.4f}</td><td>{b-a:+.4f}</td></tr>"
page+=f"""</tbody></table></section><h2>Reconstruction</h2>
<p>Original digits above, tokenizer reconstructions below. At epoch {vq['epoch']} the shared tokenizer reached {vq['val_psnr']:.2f} dB PSNR and {vq['val_ssim']:.3f} SSIM on the first 64 validation clips.</p>
<img style="max-width:512px" src="{gif("shared/recon_ep"+str(vq["epoch"])+".gif")}" alt="Digit reconstruction">
<h2>Experiment design</h2>
<p>MNIST, scikit-learn digits, rendered letters and shapes each contributed 240 training and 24 validation clips. Each 32 × 32 clip contains eight frames of one bouncing object. A 3D vector-quantized autoencoder compresses it to 64 codes on a 4 × 4 × 4 grid. Each decoder trained for 4,000 updates with the same batch schedule.</p>
<p>SmolLM2-135M-Instruct maps sample requests to short captions. Frozen T5-small encodes the captions. The training captions come from dataset labels. Both language models remain frozen.</p>
<p>These small, single-seed runs use different parameter counts. Blurring and incorrect objects can occur. Visual prefixes come from a full-clip encoder with temporal context, so continuation scores can include future information. A separate test split would be needed for independent performance claims.</p></html>"""
Path("Report.html").write_text(page,encoding="utf-8")
