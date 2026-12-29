"""CPU-only test of notebook postprocessing. No inference or retained outputs."""
import json, sys, tempfile, shutil, os
from pathlib import Path
import cv2 as cv

root = Path(__file__).resolve().parent
cells = json.loads((root / "HanfuGarden.ipynb").read_text())["cells"]
env = dict(sys=sys, d=str(root / "vendor"), __name__="test")
with tempfile.TemporaryDirectory() as tmp:
    prior = Path.cwd()
    try:
        os.chdir(tmp)
        for i in range(2):
            shutil.copyfile(root / "Kaggle_output/Alpine.mp4", f"Garden{i}.mp4")
        for cell in cells[3:5]:
            code = "".join(cell["source"])
            exec("\n".join(s for s in code.splitlines() if not s.startswith(("wanrun(", "display("))), env)
        for name in ["Garden10.mp4", "Garden_Watercolor.mp4"]:
            cap = cv.VideoCapture(name)
            assert cap.get(5) == 12
            for i in range(120):
                ok, frame = cap.read()
                assert ok and frame.shape == (720,1280,3)
            assert not cap.read()[0]
            cap.release()
            print(name, "fixture passed")
    finally:
        os.chdir(prior)
