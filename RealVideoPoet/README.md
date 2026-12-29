# RealVideoPoet

Open Gallery.html to inspect samples offline. For interactive generation run StartStudio.cmd on Windows or python studio.py and open the address it prints. The server binds to the loopback interface. Use Ctrl+C in its terminal to stop. Install dependencies on a new computer with python -m pip install -r requirements.txt. Use Python 3.11+ and GPU-enabled PyTorch for faster training.

## Reproduction

Run commands inside the extracted project folder. Training overwrites the four .pt and .json files, so use a fresh copy to preserve results.

    python model.py 1500
    python generate.py
    python examples.py
    python studio.py --check
    python gallery.py

The training script uses cached visual codes and frozen T5-small embeddings. No raw video download is required. To rebuild the pedestrian cache from pedestrians.avi run python media.py with T5-small available. For a custom prompt the studio loads T5-small locally or from Hugging Face on first use. Action presets do not require network access.

## Inputs and provenance

The UCF101 subset, 64px VQ-VAE, frozen text features, 2x spatial upsampler and reference decoder come from the existing VideoPoet_Lite project on this computer. The source folder was left intact. codec.py and reference.py adapt its inference modules. codes64.npz contains discrete codes, labels, class names and the existing split for 6,711 videos across 54 actions. The second source is OpenCV's vtest.avi pedestrian sequence, divided into 49 consecutive non-overlapping windows of 16 frames. The final ten windows are held out. This is a small second source with the same camera and scene across splits. The archive is for local coursework. Check source permissions before publishing data or weights.

## Four new models

Each compact decoder has three layers, four attention heads and width 128. Each training update samples eight four-frame windows from 4,844 clips. All four use the same random window schedule, 512 visual codes and pooled T5 input. The first visual token follows a start symbol. The models predict subsequent codes causally with previous-frame context.

* GPT-style uses learned absolute positions, LayerNorm and GELU.
* Llama-style uses rotary position encoding, RMSNorm and SwiGLU. It is trained from scratch and contains no Meta weights.
* Multimodal applies a learned gate to text and visual features.
* VideoPoet-style adds task embeddings and suffix prediction for text, image, continuation and right-half completion.

The architecture is inspired by the VideoPoet presentation. These small visual language models are research prototypes. The original large model, audio, arbitrary masks and full zero-shot generation are outside this implementation. The reference is a pre-existing larger decoder and excluded from the comparison.

## Reading results

Each model JSON records training losses and held-out teacher-forced next-token accuracy and negative log likelihood on the first four frames of each held-out clip. Comparisons cover 1,906 UCF101 clips and ten walking windows separately. These measurements cannot establish prompt fidelity or realistic motion. The models often generate indistinct colors, blurry subjects and temporal drift. The task samples include observed context. Inpainting preserves the left half after resizing and predicts the right half. It uses a fixed four-frame mask. Continuation uses the final two input frames or eight for the reference. Generated samples are 128px square, silent, 6 fps. Twelve-frame outputs extend a four-frame window using two-frame overlap. The reference generates 16 frames. Samples use seed 37 and temperature 0.9.

## Sources

- VideoPoet paper https://arxiv.org/abs/2312.14125
- UCF101 https://www.crcv.ucf.edu/data/UCF101.php
- Pedestrian footage https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi
- Text encoder https://huggingface.co/google-t5/t5-small

## Final evaluation and cloud demonstration

For the Kaggle CogVideoX demonstration import MiniVideoPoet_Kaggle_T4.ipynb with Internet and GPU enabled. It runs independently of the research files. FULL_RUN=False requests 17 frames with 12 denoising steps. FULL_RUN=True requests 49 frames and 40 steps. A 1080p export is an aspect-preserving upscale. Download CogVideoX_results.zip from the output area. The separate Pretrained.ipynb demonstrates LTX-Video. Neither is trained here.

For evaluation, install torchvision and matplotlib alongside requirements.txt. Run evaluate_video.py, clip_score.py and figures.py in that order. The four cached generation arrays and real_eval.npz are provided for the 54-action comparison. Re-evaluating with new weights requires fresh generated arrays. CLIP uses openai/clip-vit-base-patch32. Its weights are downloaded on first use. The reported R3D-18 distance is an exploratory proxy, distinct from I3D-based FVD. The report source additionally requires python-docx.

## Lake demonstration
Open Gallery.html after extraction. The last section plays the enhanced lake demo. For the recorded pair leave FULL_RUN=False and execute the optional final cell after the short test. This separate cell uses 49 frames, 25 steps and seed 2031. Its Lake49 files are separate from CogVideoX_results.zip. Download Lake49_native.mp4 directly from Output. The included Lake49_settings.json records the settings transcribed from the draft.
For local enhancement run python enhance.py Kaggle_output/Lake49_native.mp4 with CUDA, torch, opencv-python and imageio-ffmpeg. Real-ESRGAN x4plus weights are downloaded separately. Both videos use 8 fps. The 1920 x 1080 versions preserve the original aspect ratio with side borders. These demonstrations are excluded from the trained-model comparison.

## Prompt sensitivity experiment
Run python prompt_test.py with T5-small available. See prompt_test.json for unrounded results. On 161 held-out clips across four familiar actions, score the first four frames with teacher forcing. A win means the correct prompt has lower mean token negative log likelihood than the average of the other three prompts. Original / reworded win percentages were GPT 91.3 / 69.6, Llama 95.0 / 50.3, multimodal 91.9 / 89.4, VideoPoet 94.4 / 85.7. This limited probe uses one paraphrase per action. It measures conditioning, not generated video quality or unseen-class performance.
Research reference https://arxiv.org/abs/2312.14125

## Multitask lab supplement
Open Gallery.html offline. StartStudio.cmd launches the interactive server at http://127.0.0.1:8765. Use examples/input.png for animation, examples/input.mp4 for visual editing and examples/tones.mp4 for sound tasks. Run python avtrain.py to reproduce the two extra checkpoints, python extensions.py for examples and python check_studio.py for local HTTP tests. Multitask_Kaggle.ipynb expects this archive as private Kaggle input and Internet enabled. It was syntax checked locally only.
The earlier report covers the original four models. These additions are separate exploratory experiments:
* unconditional.pt adapts the visual checkpoint for 200 steps with zero text on real training clips. The initial four frames use the zero condition, followed by rolling prediction.
* Outpainting fits the source into the left half and fills the right half using the inpainting decoder. It changes the aspect ratio. Stylization is Canny plus a color palette. Neither is a separately learned task.
* av.pt is a separate two-block causal Transformer trained for 1500 updates on procedural sequences. Eight tones correspond to eight horizontal positions. Sound is represented by dominant frequency, vision by brightest column. Video-to-audio synthesizes notes. AV continuation retains one frame and four audio chunks, then renders a moving dot and tones. These are limited synthetic demonstrations without natural sound or scene understanding.
* av_metrics.json keys 16,17,18 are audio to position, position to audio and joint continuation token accuracy on 128 fresh draws per task from the same generator. Repeated patterns are possible, especially for the small continuation vocabulary. These scores do not measure real-world performance. No claim of unified nine-task training or zero-shot reproduction.
Neural continuation: run motion.py then predict_motion.py. The CNN learns displacement on crops from frames 0-599 of pedestrians.avi. With bounded displacement, scale 0.3 was selected on frames 600-609. Mean one-step PSNR over 59 later examples from this same scene was 25.90 dB versus 25.56 for copying. This is exploratory, with no independent scene test. Five-step rollout uses damped displacement and can appear nearly static and may distort subjects. The baseline token model remains available by unchecking Source detail.


## Blue hour at the harbor
Open Gallery.html after extracting the ZIP. Harbor_Kaggle.ipynb reproduces the two inference stages with GPU and Internet enabled. This local notebook reorganizes the Kaggle draft into a shared setup and two separate workers. The original Kaggle runtime was a Tesla T4. The trained research decoders do not produce these two demos.

1. THUDM/CogVideoX-2b, seed 2041, 22 denoising steps, guidance 6.0. The input is a written description of a waterfront with two pedestrians. HarborNight.mp4 contains 17 frames at 8 fps, 720 x 480.
2. The first frame is resized and center-cropped to 1024 x 576. HarborInput.png records the exact input. stabilityai/stable-video-diffusion-img2vid, seed 2042, 20 denoising steps, motion bucket 65. HarborMotion.mp4 contains 14 new frames at 7 fps. This is a separate animation of the same starting scene. Do not concatenate the clips as a continuous shot.
3. Local Real-ESRGAN exports preserve aspect ratio. The 3:2 clip has side bars. The 16:9 clip fills the screen. Upscaling does not increase the native generation resolution. Run python enhance.py Kaggle_output/HarborNight.mp4 and repeat with HarborMotion.mp4, then run harbor_check.py, gallery.py and check_harbor.py.
4. City_results.md documents a different experiment using the actual city reference footage, the small local motion networks and simple baselines. Pixel differences in harbor_metrics.json are descriptive and do not measure perceptual quality.

Model cards and intended use:
https://huggingface.co/THUDM/CogVideoX-2b
https://huggingface.co/stabilityai/stable-video-diffusion-img2vid

## Alpine gallop

Open Alpine.ipynb on Kaggle with Internet enabled and two T4 GPUs. The notebook includes a JPEG copy of the generated reference Alpine.png. The pretrained Wan 2.2 TI2V 5B model conditions on this image and a prompt. It generates 61 frames, cropped from 1280 by 736 to 1280 by 720 and played at 12 fps. This slow-motion demo is separate from the four trained research variants.

Save the output as Kaggle_output/Alpine.mp4. Run python alpine_style.py followed by python gallery.py. The watercolour treatment uses mean-shift smoothing, luminance bands, local contours and a fixed paper texture. Backward optical flow aligns the previous stylized frame. Colour differences reduce its contribution at occlusions. This is a deterministic postprocessing baseline with no additional model training. The six-frame sheet samples frames 0, 12, 24, 36, 48 and 60.
