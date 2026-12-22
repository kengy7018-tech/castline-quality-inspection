"""python -m qc.export_web -> app/data/: float16 weights, layer list, image atlas, results."""
import base64, json, math
import cv2, numpy as np
from . import config as C, tail
from .features import split_backbone

def main():
    out = C.ROOT / "app" / "data"
    out.mkdir(parents=True, exist_ok=True)
    trunk, tail_ops, _ = split_backbone()
    p = dict(np.load(C.MODELS / "tail_params.npz"))
    ops = trunk + tail.to_ops(p, tail_ops)
    blobs, spec, offset = [], [], 0
    def put(a):
        nonlocal offset
        a = np.ascontiguousarray(a, "<f2").ravel()
        blobs.append(a)
        offset += a.size
        return offset - a.size
    for o in ops:
        if o["op"] == "add":
            spec.append(dict(op="add", src=o["src"], src2=o["src2"], out=o["out"]))
            continue
        cout, cin, k, _ = o["w"].shape
        w = o["w"][:, 0].transpose(1, 2, 0) if o["g"] > 1 else o["w"].transpose(2, 3, 1, 0)  # (k,k,C) | (k,k,in,out)
        spec.append(dict(op="conv", src=o["src"], out=o["out"], k=k, s=o["s"], p=o["p"], g=o["g"], cin=cin * o["g"], cout=cout,
                         relu=o["relu"], w=put(w), b=put(o["b"])))
    head = dict(w=put(p["head.w"]), b=float(p["head.b"]))
    (out / "model.bin").write_bytes(np.concatenate(blobs).tobytes())

    d = np.load(C.WORK / "data.npz")
    o = np.load(C.WORK / "test_outputs.npz")
    R = json.loads((C.REPORTS / "metrics.json").read_text())
    errs = np.load(C.WORK / "error_images.npz")["images"]
    tiles = list(d["images"][o["index"]]) + list(errs)
    cols = 16
    atlas = np.zeros((math.ceil(len(tiles) / cols) * 224, cols * 224), np.uint8)
    for i, t in enumerate(tiles):
        atlas[i // cols * 224:i // cols * 224 + 224, i % cols * 224:i % cols * 224 + 224] = t
    cv2.imwrite(str(out / "atlas.png"), atlas, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    guard = np.load(C.MODELS / "guard.npz")
    q = np.clip(np.round(guard["thumbs"] * 512), -127, 127).astype(np.int8)
    (out / "guard.bin").write_bytes(q.tobytes())

    # JSON copies of the binaries, so the page also loads over public share links
    for name in ("model", "guard"):
        b64 = base64.b64encode((out / f"{name}.bin").read_bytes()).decode()
        (out / f"{name}.weights.json").write_text(json.dumps({"b64": b64}))
    (out / "guard.bin").unlink()  # only the JSON copy is used by the page

    meta = json.loads((C.MODELS / "model.json").read_text())
    test = [dict(t=int(i), y=int(d["labels"][k]), p=round(float(prob), 5), f=str(d["files"][k]))
            for i, (k, prob) in enumerate(zip(o["index"], o["probs"]))]
    cases = [dict(c, t=len(test) + i) for i, c in enumerate(R.pop("error_cases"))]
    (out / "model.json").write_text(json.dumps(dict(spec=spec, head=head, mean=meta["mean_bgr"], scale=meta["scale"])))
    (out / "data.json").write_text(json.dumps(dict(
        threshold=meta["threshold"], review=meta.get("review_band", [.2, .8]), cols=cols, test=test, cases=cases,
        guard=dict(n=len(q), min=float(guard["min_similarity"])), metrics=R,
        audit=json.loads((C.REPORTS / "data_audit.json").read_text()),
        history=json.loads((C.REPORTS / "history.json").read_text()))))
    for f in sorted(out.iterdir()):
        print(f.name, f.stat().st_size // 1024, "KB")

if __name__ == "__main__":
    main()
