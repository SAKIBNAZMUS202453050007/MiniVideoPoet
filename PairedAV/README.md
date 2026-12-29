# Mini VideoPoet

A small, end-to-end re-implementation of the multimodal video/audio generation
pipeline described in *VideoPoet: A Large Language Model for Zero-Shot Video
Generation* (Kondratyuk et al., ICML 2024). The codebase demonstrates the full
VideoPoet design at a proof-of-concept scale:

```
text / image / video / audio / caption
        │
        ▼
┌─────────────────────────────┐
│  Discrete tokenizers        │  video VQ (2D Conv + VQ), audio VQ (1D Conv + VQ)
└─────────────────────────────┘
        │  visual tokens  +  audio tokens
        ▼
┌─────────────────────────────┐
│  Multi-modal AR Transformer │  decoder-only, task embedding, optional T5 text
└─────────────────────────────┘
        │  low-resolution token sequence
        ▼
┌─────────────────────────────┐
│  Token super-resolution head│  predicts higher-resolution tokens
└─────────────────────────────┘
        │
        ▼
  decode → GIF frames + WAV audio
```

## What is implemented

| Component | File | Notes |
|---|---|---|
| Video VQ tokenizer | `src/models/vq_video.py` | frame-wise 2D encoder/decoder, VQ codebook, straight-through |
| Audio VQ tokenizer | `src/models/vq_audio.py` | 1D encoder/decoder, VQ codebook |
| Multimodal AR model | `src/models/ar.py` | decoder-only Transformer, causal mask, task + text conditioning |
| Super-resolution head | `src/models/superres.py` | token-space upsampler with top-k sampling |
| Text encoder | `src/text_encoder.py` | frozen T5-small wrapper; masked mean+max pooling; zero-vector fallback offline |
| Datasets | `src/data.py` | synthetic moving-blob fallback + real clip folder |
| Tokenizer training | `src/train_tokenizer.py`, `src/train_audio_vq.py` | video and audio VQ training |
| Token cache | `src/tokenize_dataset.py` | caches visual/audio tokens to `.pt` |
| AR training | `src/train_ar.py` | mixes visual+audio tokens, tasks randomly |
| Super-res training | `src/train_superres.py` | next-token prediction on visual tokens |
| Inference pipeline | `src/inference.py` | loads all checkpoints, generates, decodes media |
| Sampling CLI | `src/sample.py` | runs all 10 tasks, exports GIF + WAV |
| Evaluation | `src/evaluate.py` | tokenizer PSNR / SSIM, writes `eval_results.json` |
| Gradio demo | `src/demo.py` | task dropdown, prompt, temperature, top-k, super-res |

Supported AR tasks (see `TASK_IDS` in `src/models/ar.py`):
`uncond`, `t2v`, `i2v`, `future`, `inpaint`, `outpaint`, `stylize`, `a2v`,
`v2a`, `av_continue`.

## Project layout

```
MiniVideoPoet/
├── configs/
│   ├── multimodal_smoke.yaml   # tiny CPU-safe smoke test (4GB VRAM friendly)
│   ├── multimodal_base.yaml    # larger synthetic run for a cloud GPU
│   └── multimodal_real.yaml    # real paired video/audio/caption clips
├── data/
│   ├── moving_digits/         # synthetic fallback (generated on the fly)
│   └── real_clips/            # put your own clips here (see below)
├── src/
│   ├── config.py  data.py  utils.py  inference.py  sample.py  evaluate.py  demo.py
│   ├── train_tokenizer.py  train_audio_vq.py  tokenize_dataset.py
│   ├── train_ar.py  train_superres.py
│   └── models/  ar.py  vq_video.py  vq_audio.py  superres.py
├── outputs/                   # checkpoints, caches, samples, metrics
├── requirements.txt
├── setup.ps1 / setup.sh       # create venv and install deps
├── run_smoke.ps1 / run_smoke.sh
└── notebooks/                 # Colab / Kaggle GPU runners
```

## Quick start (local, Windows / PowerShell)

```powershell
# 1. Create venv and install dependencies
./setup.ps1

# 2. Activate the venv (setup script already prints the path)
. .\.venv\Scripts\Activate.ps1

# 3. Run the full smoke pipeline end to end
./run_smoke.ps1
```

Equivalent manual commands (the venv Python is used directly):

```powershell
$py = ".\.venv\Scripts\python.exe"

# train video and audio VQ tokenizers
& $py -m src.train_tokenizer --config configs/multimodal_smoke.yaml
& $py -m src.train_audio_vq  --config configs/multimodal_smoke.yaml

# cache discrete tokens for train / val
& $py -m src.tokenize_dataset --config configs/multimodal_smoke.yaml

# train AR transformer and super-resolution head
& $py -m src.train_ar         --config configs/multimodal_smoke.yaml
& $py -m src.train_superres   --config configs/multimodal_smoke.yaml

# evaluate tokenizer reconstruction, then sample all tasks
& $py -m src.evaluate         --config configs/multimodal_smoke.yaml --num 16
& $py -m src.sample           --config configs/multimodal_smoke.yaml --num 1

# launch the Gradio demo
& $py -m src.demo             --config configs/multimodal_smoke.yaml --port 7860
```

Linux / macOS:

```bash
bash setup.sh
bash run_smoke.sh
```

## Configuration

Three configs are provided. Every stage reads the same YAML; `output_dir`
stores checkpoints and caches for that run.

- **`multimodal_smoke.yaml`** — 256 train / 64 val clips, `d_model=128`, 2
  layers, `max_len=256`, CPU-only. This is the config that was actually run
  and verified on this machine.
- **`multimodal_base.yaml`** — 4000 clips, `d_model=512`, 10 layers, T5
  text conditioning. Designed for a cloud GPU (Colab/Kaggle T4/P100/A100).
- **`multimodal_real.yaml`** — reads real paired clips from `data/real_clips`.

### Real clip folder format

Each clip is a subfolder under `data/real_clips/`:

```
data/real_clips/
├── clip_001/
│   ├── video.mp4
│   ├── audio.wav
│   └── caption.txt
└── clip_002/ ...
```

`audio.wav` is 16 kHz mono; `caption.txt` holds one text description.

MP4 frames are read with torchvision when a video backend exists, otherwise with
`imageio` + the bundled `imageio-ffmpeg` binary (listed in `requirements.txt`),
so clips load on machines without a system FFmpeg. If `data/real_clips` is empty,
the pipeline automatically falls back to the synthetic dataset.

A real-clip run (`multimodal_real.yaml`, 17 open-source sample clips — 13 train / 4 val
hold-out, 4 GB tuned size, 20 epochs) completes end to end: local PSNR ≈ 14.89 /
SSIM ≈ 0.604 (clips are trimmed to 48×48 MP4 to keep the dataset light). The AR
sequence window covers the full 12-frame video (1728 visual tokens), so generated
GIFs come out as 10–12 frames instead of a single still. The tokenizer keeps the
best checkpoint by validation reconstruction loss instead of the final overfit
epoch, and the decoder has a wider mid channel. This config also wires genuine
T5-small text conditioning (encoder kept on CPU to save VRAM) and image/audio
prefix conditioning into the AR transformer. The Kaggle Tesla T4 cloud rerun
with the same 17 clips gives **PSNR ≈ 15.26 / SSIM ≈ 0.646** over the 4 val clips.

## GPU run (local RTX 3050, 4 GB)

The code auto-selects CUDA when available (`src/utils.py:get_device`). The venv
ships a CUDA build of PyTorch (`torch+cu132`). A memory-tuned config
`configs/multimodal_gpu.yaml` (batch 1, 48×48 frames, `max_len=192`) runs the
whole pipeline on the RTX 3050 Laptop GPU without OOM:

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m src.train_tokenizer --config configs/multimodal_gpu.yaml
& $py -m src.train_audio_vq  --config configs/multimodal_gpu.yaml
& $py -m src.tokenize_dataset --config configs/multimodal_gpu.yaml
& $py -m src.train_ar         --config configs/multimodal_gpu.yaml
& $py -m src.train_superres   --config configs/multimodal_gpu.yaml
& $py -m src.evaluate         --config configs/multimodal_gpu.yaml --num 16
& $py -m src.sample           --config configs/multimodal_gpu.yaml --num 1
```

Verified: all modules report `cuda:0`, tokenizer PSNR ≈ 19.1 dB / SSIM ≈ 0.92,
and 9 GIFs + 1 WAV exported to `outputs/multimodal_gpu/samples/`. The 4 GB card
still cannot hold the `base`/`real` configs; use cloud GPU for those.

## Cloud GPU (Kaggle / Colab)

The local RTX 3050 (4 GB VRAM) only comfortably runs the smoke config. For
the `base` or `real` configs, use a cloud GPU:

- **Colab**: open `notebooks/colab_video_poet.ipynb` in Colab, set
  *Runtime → Change runtime type → GPU*, upload the source zip to the Files panel,
  then run the cells.
- **Kaggle**: open `notebooks/kaggle_video_poet.ipynb`, attach the
  `nazmuslimon/minivideopoet` dataset, enable GPU T4 ×2, then run the cells.

Both notebooks: install `requirements.txt`, select the memory-tuned
`multimodal_gpu.yaml` config, run the same stage order as `run_smoke`, and
download outputs. On cloud runners the source mount is read-only, so outputs are
redirected under the writable working mount (`/kaggle/working` on Kaggle,
`/content` on Colab).

### Verified Kaggle T4 cloud run

The pipeline was run end to end on a Kaggle Tesla T4 GPU
(kernel: `nazmuslimon/minivideopoet-kaggle-gpu-run`, dataset:
`nazmuslimon/minivideopoet`) with `multimodal_gpu.yaml`:

- Tokenizer reconstruction: **PSNR ≈ 18.88 dB, SSIM ≈ 0.916** over 32 val clips.
- Video VQ loss 9.61 → 0.28; audio VQ loss 0.0142 → 0.00033; AR loss
  3.76 → 1.69; super-resolution loss 1.13 → 0.73.
- All 10 tasks sampled: 9 GIFs + a `v2a.wav`, plus checkpoints, token caches and
  metric JSON in the output archive.

The Colab notebook follows the same stage order; the synthetic fallback also
activates automatically if `data/real_clips` is left empty.

### Verified Kaggle T4 real-clip run

The same kernel was rerun on Tesla T4 with `multimodal_real.yaml` (17 open clips,
13 train / 4 val): **PSNR ≈ 15.26 dB, SSIM ≈ 0.646** over the 4 val clips; all
10 tasks sampled to 9 GIFs + `v2a.wav`, with checkpoints, token caches and metric
JSON in the output archive. Local RTX 3050 gives PSNR ≈ 14.89 / SSIM ≈ 0.604 on
the same split. Generated GIFs carry 10–12 frames; the i2v prefix frame matches the
input image (frame-0 MAE ≈ 0.011) before the continuation frames evolve.

The AR checkpoint records `text_kind=t5-small`, `text_dim=1024` (mean-pool ++
max-pooled T5-small). The text signal passes through a two-layer MLP and a learned
per-dimension sigmoid gate before being added to the token states. A same-seed
test with two contrasting captions (rabbit in a forest vs. jellyfish underwater)
changes 1082/1728 generated tokens (≈62.6%), confirming the caption actually
conditions the output. Sampling also exports a `t2v_alt.gif` with a contrasting
caption for comparison. Image/audio prefixes are prepended to the AR sequence for
i2v, future, inpaint, outpaint, stylize, a2v and av_continue.

### Text-to-video conditioning improvements (v11)

- **Encoder**: masked mean-pool is joined with a masked max-pool so the strongest
  token signal is not lost; padded tokens are excluded from both pools.
- **AR conditioning**: single linear bias replaced by an MLP (`Linear→GELU→LayerNorm
  →Linear`) plus a learned gate, so text modulates rather than just biases tokens.
- **Captions**: each real clip's `caption.txt` was rewritten with concrete
  subject / setting / action / mood (forest rabbit, underwater jellyfish, rocky
  rider, steampunk machine) instead of generic boilerplate.
- Local v11 (24 clips, 18 train / 6 val): AR loss 2.65 → 0.68; tokenizer
  reconstruction PSNR 15.47 / SSIM 0.538 (VQ tokenizer unchanged by this stage).
- Cloud T4 v11 (same 24 clips, 18 train / 6 val, kernel
  `nazmuslimon/minivideopoet-kaggle-gpu-run`): tokenizer reconstruction
  **PSNR ≈ 15.13 dB / SSIM ≈ 0.436** over 6 val clips; AR train loss
  **2.408 → 0.496**; super-resolution loss 2.658 → 0.627; video VQ val loss
  0.394 → 0.155; audio VQ train loss 0.026 → 0.000246. The AR checkpoint
  records `text_kind=t5-small`, `text_dim=1024`. All 10 tasks were sampled
  (t2v, t2v_alt, i2v, future, inpaint, outpaint, stylize, a2v, v2a,
  av_continue) with checkpoints, token caches and metric JSON in the output
  archive; the run finished cleanly with no Traceback / OOM.

The VQ reconstruction still stays somewhat compressed to a narrow range because
the decoder sees only a handful of clips; this is a data/underfit limit, not a
code bug. Real reconstruction quality needs many more paired clips (and ideally a
larger model) — a few sample clips cannot train a faithful VQ decoder.

## Smoke-test results (this machine)

Verified end-to-end with `configs/multimodal_smoke.yaml` (CPU):

- Video VQ, audio VQ, token cache, AR, super-res all trained and saved.
- AR: epoch 1 loss 3.37 → epoch 2 loss 0.85 (perplexity 2.3).
- Super-res: epoch 1 loss 0.78 → epoch 2 loss 0.32.
- Tokenizer reconstruction: **PSNR ≈ 19.7 dB, SSIM ≈ 0.89** over 16 val clips.
- All 10 tasks sampled successfully; GIF frames and a v2a WAV exported to
  `outputs/multimodal_smoke/samples/`.

## Notes and limitations

- The smoke model is tiny; generated video/audio are not photorealistic. The
  goal is a working, inspectable pipeline that mirrors the VideoPoet stage
  order, not production-quality generation.
- `text_conditioning` is disabled in smoke; T5 loads only in `base`/`real`
  and falls back to a zero vector offline.
- Audio tokens are a flat sequence alongside visual tokens; a dedicated
  audio decoder head is a future extension.
- Checkpoints are saved under `outputs/<config_name>/`; delete them to start
  a fresh run.
