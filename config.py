from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("CASTING_DATA", ROOT / "data" / "casting_512x512"))
WEIGHTS = Path(os.environ.get("MOBILENET_DIR", ROOT / "data" / "mobilenet"))
WORK, MODELS, REPORTS = ROOT / "work", ROOT / "models", ROOT / "reports"
SIZE, SEED = 224, 42
MEAN = (103.94, 116.78, 123.68)   # BGR means used by the pretrained weights
SCALE = 0.017
CLASSES = ("ok", "defective")     # positive class = defective (1)
NEAR_DUP = 0.98                   # thumbnail correlation that links two photos into one group
