# MiniVideoPoet

**Multimodal Video Generation, Transformation and Audio Synthesis**

How much does predicting the next visual token tell us about the motion a decoder can generate? This project compares six compact decoders and studies audiovisual reconstruction, editing and task chaining. The pretrained demonstrations use separate checkpoints.

[Research report (35 pages)](Research_Report.pdf) · [Six-model results](RealVideoPoet/SixModels/comparison.csv) · [Confusion matrices](RealVideoPoet/Confusion_Matrices) · [Video samples](demos)

## Watch the demos

**[Browse all 83 videos by experiment](demos/README.md)** · [Download the repository for offline playback](https://github.com/SAKIBNAZMUS202453050007/MiniVideoPoet/archive/refs/heads/main.zip) and open `demos/index.html`.

### Kobe Walk

![Kobe Walk preview](demos/Kobe_neural.gif)

[Open or download MP4](https://raw.githubusercontent.com/SAKIBNAZMUS202453050007/MiniVideoPoet/main/demos/Kobe_neural.mp4)

### Mountain lake

![Mountain lake preview](demos/Lake49_native.gif)

[Open or download MP4](https://raw.githubusercontent.com/SAKIBNAZMUS202453050007/MiniVideoPoet/main/demos/Lake49_native.mp4)

### Studio trio

![Studio trio preview](demos/Trio3_rhythm.gif)

[Open or download MP4](https://raw.githubusercontent.com/SAKIBNAZMUS202453050007/MiniVideoPoet/main/demos/Trio3_rhythm.mp4)

## Findings

The Llama-style decoder reached 35.63% next-token accuracy on 1,906 held-out UCF101 clips. Its generated frames changed by only 3.67 intensity levels on average, compared with 15.56 in reference footage. The report examines why accurate prediction under teacher forcing can coexist with weak motion during generation.

![Token accuracy across the six decoders](RealVideoPoet/SixModels/accuracy.png)

## Explore the experiments

| Path | Contents |
|---|---|
| [RealVideoPoet](RealVideoPoet) | Four Transformers, GRU, LSTM, action holdouts, image animation and continuation |
| [PairedAV](PairedAV) | Audio and video tokenizers, multimodal Transformer, reconstruction and synthetic smoke test |
| [notebooks](notebooks) and [src](src) | Earlier comparison pipeline for Colab and Kaggle |
| [Model graphs](RealVideoPoet/Model_Graphs) | Training, CLIP, temporal similarity, feature distance and timing |
| [Demos](demos) | Pretrained lake generation, neural style transfer on Kobe Walk and audio-driven retiming of an existing trio performance |

## Run a small experiment

Use a fresh Python environment for each experiment. For the paired prototype on Windows, open PowerShell at the repository root.

~~~powershell
cd PairedAV
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run_smoke.ps1
~~~

For the full studies, consult the [report](Research_Report.pdf) and each experiment directory. The local scripts assume the original working directories. Raw datasets, cached features, model checkpoints, generated galleries and intermediate exports are outside this public release. The six-decoder training script requires codes64.npz, walking.npz and text_emb.npy in RealVideoPoet. Provide the corresponding inputs before running those experiments. Some cloud notebooks require a GPU and separate input files.

## Research context

Inspired by [VideoPoet](https://sites.research.google/videopoet/). This independent course project does not reproduce the original model at scale. The report distinguishes locally trained outputs, pretrained inference and rule-based music demonstrations.
