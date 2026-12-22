"""python -m qc.get_data  -> fetch the dataset mirror and pretrained weights with git into data/."""
import shutil, subprocess, tempfile
from pathlib import Path
from . import config as C

SOURCES = [
    ("https://github.com/peotrannnn/Casting-Quality-Inspection-using-ML-DL",
     {"data/raw/casting_512x512/casting_512x512": C.DATA}),
    ("https://github.com/shicai/MobileNet-Caffe",
     {f: C.WEIGHTS / f for f in ("mobilenet_v2.caffemodel", "mobilenet_v2_deploy.prototxt", "LICENSE")}),
]

def main():
    for url, wanted in SOURCES:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["git", "clone", "--depth", "1", url, tmp], check=True)
            for src, dst in wanted.items():
                dst.parent.mkdir(parents=True, exist_ok=True)
                s = Path(tmp) / src
                shutil.copytree(s, dst, dirs_exist_ok=True) if s.is_dir() else shutil.copy(s, dst)
    print("done")

if __name__ == "__main__":
    main()
