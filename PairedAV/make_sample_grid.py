"""Sample frame grid from archived real-model GIFs + generated audio waveform.
CPU-only; uses recorded outputs in outputs/multimodal_real/samples."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import soundfile as sf

SAMP = "outputs/multimodal_real/samples"
OUT = "outputs/report_figures"
os.makedirs(OUT, exist_ok=True)

tasks = [
    ("uncond", "Unconditional"),
    ("t2v", "Text-to-video"),
    ("i2v", "Image-to-video"),
    ("future", "Future prediction"),
    ("inpaint", "Inpainting"),
    ("outpaint", "Outpainting"),
    ("stylize", "Stylization"),
    ("a2v", "Audio-to-video"),
    ("av_continue", "AV continuation"),
]

fig, axes = plt.subplots(3, 3, figsize=(9, 9))
for ax, (key, label) in zip(axes.flat, tasks):
    gif = os.path.join(SAMP, f"{key}.gif")
    if os.path.exists(gif):
        im = Image.open(gif)
        im.seek(im.n_frames // 2)
        arr = np.asarray(im.convert("RGB"))
        ax.imshow(arr)
    else:
        ax.text(0.5, 0.5, "n/a", ha="center", va="center")
    ax.set_title(label, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Generated samples by task (48x48, real-clip trained model)", fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "Fig_R6_sample_grid.png"))
plt.close(fig)
print("saved Fig_R6_sample_grid.png")

# Audio waveform: generated video-to-audio output
wav_path = os.path.join(SAMP, "v2a.wav")
wav, sr = sf.read(wav_path)
if wav.ndim > 1:
    wav = wav.mean(axis=1)
t = np.arange(len(wav)) / sr
fig, ax = plt.subplots(2, 1, figsize=(9,  6))
ax[0].plot(t, wav, color="#9467bd")
ax[0].set_title("Generated audio waveform (video-to-audio, v2a)")
ax[0].set_xlabel("Time (s)"); ax[0].set_ylabel("Amplitude")
Pxx, freqs, tt, im = ax[1].specgram(wav, Fs=sr, cmap="magma", NFFT=256)
ax[1].set_title("Spectrogram"); ax[1].set_xlabel("Time (s)"); ax[1].set_ylabel("Frequency (Hz)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "Fig_R7_audio_waveform.png"))
plt.close(fig)
print("saved Fig_R7_audio_waveform.png", "sr", sr, "len", len(wav))
print("DONE")
