"""Inspect the seam before using --join. Inputs are silent Wan clips."""
import sys, tempfile
from pathlib import Path
import cv2 as cv
import numpy as np
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "vendor"))
import imageio_ffmpeg as ff
source = here.parent / "Kaggle_output" / "Alpine_Watercolor.mp4"

def read(path, n):
    cap = cv.VideoCapture(str(path))
    try:
        if not cap.isOpened() or cap.get(5) != 12:
            raise ValueError(f"Expected 12 fps: {path}")
        for i in range(n):
            ok, f = cap.read()
            if not ok or f.shape != (720,1280,3):
                raise ValueError(f"Invalid frame {i} in {path}")
            yield f
        if cap.read()[0]:
            raise ValueError(f"Extra frames in {path}")
    finally:
        cap.release()

def encode(path, frames):
    w = ff.write_frames(str(path),(1280,720),fps=12,codec="libx264",quality=9,macro_block_size=1)
    w.send(None)
    try:
        for f in frames:
            w.send(cv.cvtColor(f,cv.COLOR_BGR2RGB).tobytes())
    finally:
        w.close()

def process(second, folder, join):
    from itertools import chain, islice
    # Keep frame 60, the actual conditioning frame. Omit frame 0 for exactly 10 s.
    frames = chain(islice(read(source,61),1,None),read(second,60))
    def inspect():
        tiles = []
        for i,f in enumerate(frames):
            if 57 <= i <= 62:
                tiles.append(cv.resize(f,(448,252),interpolation=cv.INTER_AREA))
            yield f
        assert cv.imwrite(str(folder/"AlpineSeam.jpg"),np.vstack([np.hstack(tiles[:3]),np.hstack(tiles[3:])]))
        print("Mean absolute pixel changes across six frames (join in middle)",
              [round(float(cv.absdiff(a,b).mean()),2) for a,b in zip(tiles,tiles[1:])])
    if not join:
        return sum(1 for _ in inspect())
    dest = folder/"Alpine10.mp4"
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        draft = Path(tmp)/dest.name
        encode(draft,inspect())
        assert sum(1 for _ in read(draft,120)) == 120
        draft.rename(dest)
    print("Verified 120 frames, 720p, 12 fps, 10 seconds")

if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            sample = folder/"fixture.mp4"
            encode(sample,reversed(list(read(source,61))[:-1]))
            process(sample,folder,True)
    else:
        process(source.with_name("AlpineNext.mp4"),here,sys.argv[1:]==["--join"])
