"""Download reachable open-source MP4 clips from archive.org into data/real_clips.

Each new clip gets video.mp4, a generated 16 kHz mono audio.wav (220 Hz sine,
matching the synthetic-audio convention used by the real loader) and a
caption.txt. Only files that decode to at least one frame are kept.
"""
import os
import ssl
import urllib.request
import socket

import numpy as np
import soundfile as sf

try:
    import imageio.v2 as imageio
except Exception:
    imageio = None

ROOT = os.path.dirname(os.path.abspath(__file__))
CLIP_ROOT = os.path.join(ROOT, "data", "real_clips")
SR = 16000

# (archive.org item, mp4 file, caption)
SOURCES = [
    ("BigBuckBunny_124", "Content/big_buck_bunny_720p_surround.mp4",
     "Big Buck Bunny open-source animated short: a rabbit moves through a sunny forest."),
    ("ElephantsDream", "ed_1024_512kb.mp4",
     "Elephants Dream open-source animation: surreal machine and hand crafted scenes."),
    ("ElephantsDream", "ed_hd_512kb.mp4",
     "Elephants Dream alternate take: calm abstract interior with gentle motion."),
    ("Sintel", "sintel-2048-stereo_512kb.mp4",
     "Sintel open-source cinematic short: a lone rider travels across rocky terrain."),
]

CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE
socket.setdefaulttimeout(60)


def download(item, fname, dest):
    url = f"https://archive.org/download/{item}/{fname}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, context=CTX) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)


def make_audio(path, freq=220.0, dur=1.0):
    t = np.linspace(0, dur, int(SR * dur), endpoint=False)
    wav = 0.2 * np.sin(2 * np.pi * freq * t)
    sf.write(path, wav.astype(np.float32), SR)


def frames_ok(path):
    if imageio is None or not os.path.exists(path):
        return False
    try:
        reader = imageio.get_reader(path)
        n = reader.count_frames()
        reader.get_data(0)
        reader.close()
        return n >= 1
    except Exception:
        return False


def next_index():
    existing = [d for d in os.listdir(CLIP_ROOT) if d.startswith("clip_")]
    return max((int(d.split("_")[1]) for d in existing), default=0)


def main():
    os.makedirs(CLIP_ROOT, exist_ok=True)
    idx = next_index()
    for item, fname, caption in SOURCES:
        idx += 1
        name = f"clip_{idx:03d}"
        folder = os.path.join(CLIP_ROOT, name)
        os.makedirs(folder, exist_ok=True)
        video_path = os.path.join(folder, "video.mp4")
        audio_path = os.path.join(folder, "audio.wav")
        cap_path = os.path.join(folder, "caption.txt")
        try:
            print(f"Downloading {item}/{fname} -> {name}")
            download(item, fname, video_path)
            if not frames_ok(video_path):
                print(f"  SKIP {name}: video did not decode")
                os.remove(video_path)
                os.rmdir(folder)
                idx -= 1
                continue
            make_audio(audio_path)
            with open(cap_path, "w", encoding="utf-8") as f:
                f.write(caption)
            print(f"  OK {name}: {os.path.getsize(video_path)//1024} KB, caption saved")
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
