"""Segment reachable Blender open movies into extra non-overlapping clips.

Each source film is downloaded once to a temp file, then several 16 s windows
are cut, resized to 48x48 12 fps MP4, and saved under data/real_clips as new
clip_NNN folders with audio.wav + caption.txt.
"""
import os
import ssl
import subprocess
import tempfile
import urllib.request
import socket

import numpy as np
import soundfile as sf

import imageio_ffmpeg

ROOT = os.path.dirname(os.path.abspath(__file__))
CLIP_ROOT = os.path.join(ROOT, "data", "real_clips")
SR = 16000
FF = imageio_ffmpeg.get_ffmpeg_exe()

CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE
socket.setdefaulttimeout(90)

# (archive item, filename, [(offset_sec, caption), ...])
SOURCES = [
    ("BigBuckBunny_124", "Content/big_buck_bunny_720p_surround.mp4", [
        (25, "Big Buck Bunny: forest meadow scene with the rabbit moving among trees."),
        (70, "Big Buck Bunny: grove scene as the rabbit approaches the bird and rodent."),
        (115, "Big Buck Bunny: open clearing scene with calm animated motion."),
    ]),
    ("Sintel", "sintel-2048-stereo_512kb.mp4", [
        (20, "Sintel: rocky mountain trail with the rider walking across cliffs."),
        (65, "Sintel: sheltered valley scene with cinematic natural motion."),
        (110, "Sintel: open highland scene following the rider's journey."),
    ]),
    ("ElephantsDream", "ed_1024_512kb.mp4", [
        (75, "Elephants Dream: abstract machine interior with slow mechanical motion."),
    ]),
]


def download(item, fname, dest):
    url = f"https://archive.org/download/{item}/{fname}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, context=CTX) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)


def make_audio(path, dur=1.0, freq=220.0):
    t = np.linspace(0, dur, int(SR * dur), endpoint=False)
    wav = 0.2 * np.sin(2 * np.pi * freq * t)
    sf.write(path, wav.astype(np.float32), SR)


def next_index():
    existing = [d for d in os.listdir(CLIP_ROOT) if d.startswith("clip_")]
    return max((int(d.split("_")[1]) for d in existing), default=0)


def main():
    os.makedirs(CLIP_ROOT, exist_ok=True)
    idx = next_index()
    tmp = tempfile.mkdtemp(prefix="mp_")
    for item, fname, segments in SOURCES:
        raw = os.path.join(tmp, os.path.basename(fname))
        try:
            print(f"Downloading {item}/{fname}")
            download(item, fname, raw)
        except Exception as e:
            print(f"  FAIL download: {type(e).__name__} {str(e)[:80]}")
            continue
        for offset, caption in segments:
            idx += 1
            name = f"clip_{idx:03d}"
            folder = os.path.join(CLIP_ROOT, name)
            os.makedirs(folder, exist_ok=True)
            video_path = os.path.join(folder, "video.mp4")
            audio_path = os.path.join(folder, "audio.wav")
            cap_path = os.path.join(folder, "caption.txt")
            try:
                subprocess.run(
                    [FF, "-y", "-ss", str(offset), "-i", raw, "-t", "16",
                     "-vf", "scale=48:48,fps=12", "-c:v", "libx264",
                     "-b:v", "384k", "-pix_fmt", "yuv420p", "-an", video_path],
                    check=True, capture_output=True,
                )
                if not os.path.exists(video_path) or os.path.getsize(video_path) < 1000:
                    raise RuntimeError("empty cut")
                make_audio(audio_path)
                with open(cap_path, "w", encoding="utf-8") as f:
                    f.write(caption)
                print(f"  OK {name} @{offset}s {os.path.getsize(video_path)//1024}KB")
            except Exception as e:
                print(f"  FAIL {name}: {type(e).__name__} {str(e)[:80]}")
                if os.path.exists(video_path):
                    os.remove(video_path)
                if os.path.isdir(folder):
                    os.rmdir(folder)
                idx -= 1

    total = len([d for d in os.listdir(CLIP_ROOT) if d.startswith("clip_")])
    print(f"Total clips now: {total}")


if __name__ == "__main__":
    main()
