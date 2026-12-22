"""Inference: python -m qc.infer image.jpg [more.jpg ...] [--cam heat.png]"""
import argparse, json, time
import cv2, numpy as np
from . import config as C, data, onnxio
from .features import preprocess

class Inspector:
    def __init__(self, model_dir=C.MODELS):
        self.meta = json.loads((model_dir / "model.json").read_text())
        blob = (model_dir / "casting_qc.onnx").read_bytes()
        self.sess = onnxio.session(blob)
        g = model_dir / "guard.npz"
        self.guard = np.load(g) if g.exists() else None

    def raw(self, grays):
        """grays already 224x224 uint8 -> (probabilities, cams)."""
        prob, cam = self.sess.run(None, {"data": preprocess(grays)})
        return prob[:, 0], cam[:, 0]

    def inspect(self, gray):
        t0 = time.perf_counter()
        g = data.to_size(gray)
        prob, cam = self.raw([g])
        p, reasons = float(prob[0]), []
        if self.guard is not None:
            t = data.thumbs([g])[0] if g.std() > 1 else np.zeros(4096)
            sim = float((self.guard["thumbs"] @ t).max())
            if sim < float(self.guard["min_similarity"]):
                reasons.append(f"unfamiliar image (similarity {sim:.2f} to any training part)")
        lo, hi = self.meta.get("review_band", (0.2, 0.8))
        if lo <= p <= hi:
            reasons.append("low confidence")
        decision = "REVIEW" if reasons else ("DEFECTIVE" if p >= self.meta["threshold"] else "ACCEPTABLE")
        return dict(decision=decision, probability_defective=round(p, 4), threshold=self.meta["threshold"],
                    reasons=reasons, latency_ms=round((time.perf_counter() - t0) * 1000, 1), cam=cam[0])

def overlay(gray, cam):
    heat = cv2.resize(np.maximum(cam, 0), gray.shape[::-1], interpolation=cv2.INTER_CUBIC)
    heat = np.clip(heat / max(heat.max(), 1e-6), 0, 1)
    color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    a = (heat * .6)[..., None]
    return (cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) * (1 - a) + color * a).astype(np.uint8)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--cam", help="write heatmap overlay of the last image")
    a = ap.parse_args()
    insp = Inspector()
    for f in a.images:
        gray = data.load_gray(f)
        r = insp.inspect(gray)
        cam = r.pop("cam")
        print(json.dumps(dict(file=f, **r)))
        if a.cam:
            cv2.imwrite(a.cam, overlay(gray, cam))

if __name__ == "__main__":
    main()
