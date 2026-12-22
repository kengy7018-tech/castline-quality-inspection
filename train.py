"""python -m qc.train  -> split audit, baselines, head training, fine-tuning, model files."""
import json, time
import numpy as np
from sklearn.linear_model import LogisticRegression
from . import config as C, data, tail, metrics, onnxio
from .augment import augment
from .features import Trunk

VIEWS, EPOCHS, BATCH = 8, 8, 32
sigmoid = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))

def predict(p, x):
    return np.concatenate([sigmoid(tail.forward(p, x[i:i + 64])[0]) for i in range(0, len(x), 64)])

def bce(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())

def main():
    rng = np.random.default_rng(C.SEED)
    d = data.build_index()
    imgs, y, split = d["images"], d["labels"], d["split"]
    C.WORK.mkdir(exist_ok=True)
    np.savez_compressed(C.WORK / "data.npz", images=imgs, labels=y, split=split.astype(str), groups=d["groups"], files=np.array(d["files"]))
    (C.REPORTS / "data_audit.json").write_text(json.dumps(d["audit"], indent=2))
    print(json.dumps(d["audit"]))
    idx = {s: np.nonzero(split == s)[0] for s in ("train", "val", "test")}

    trunk = Trunk()
    t0 = time.time()
    X = {s: trunk(imgs[idx[s]]) for s in idx}
    aug = [augment(imgs[i], rng) for _ in range(VIEWS - 1) for i in idx["train"]]
    Xtr = np.concatenate([X["train"], trunk(aug)])
    ytr = np.tile(y[idx["train"]], VIEWS).astype(np.float32)
    print(f"trunk features {Xtr.shape} in {time.time() - t0:.0f}s")

    # stage 1: frozen ImageNet features + logistic head
    zeros = tail.init(trunk.tail_ops, np.zeros(1280), 0)
    pooled = lambda x: np.concatenate([tail.forward(zeros, x[i:i + 64])[1].mean((1, 2)) for i in range(0, len(x), 64)])
    Ftr, Fva = pooled(Xtr), pooled(X["val"])
    head = min((LogisticRegression(C=c, max_iter=3000, class_weight="balanced").fit(Ftr, ytr) for c in (.003, .01, .03, .1, .3)),
               key=lambda m: bce(y[idx["val"]], m.predict_proba(Fva)[:, 1]))
    p = tail.init(trunk.tail_ops, head.coef_[0], head.intercept_[0])
    frozen = {s: predict(p, X[s]) for s in ("val", "test")}
    print("frozen head val", metrics.summary(y[idx["val"]], frozen["val"], .5))

    # stage 2: fine-tune last block + conv 1280 + head (Adam, cosine schedule, dropout, weight decay)
    best = (bce(y[idx["val"]], frozen["val"]), {k: np.copy(v) for k, v in p.items()}, 0)
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(a) for k, a in p.items()}
    pos = ytr.mean()
    weight = np.where(ytr == 1, .5 / pos, .5 / (1 - pos)).astype(np.float32)
    steps, total, history = 0, EPOCHS * (len(ytr) // BATCH), []
    for epoch in range(1, EPOCHS + 1):
        order, losses, t0 = rng.permutation(len(ytr)), [], time.time()
        for s in range(len(ytr) // BATCH):
            b = order[s * BATCH:(s + 1) * BATCH]
            z, fmap, cache = tail.forward(p, Xtr[b], cache=True)
            keep = ((rng.random((len(b), 1280)) > .2) / .8).astype(np.float32)
            z = (fmap.mean((1, 2)) * keep) @ p["head.w"] + p["head.b"]
            prob = sigmoid(z)
            losses.append(bce(ytr[b], prob))
            g = tail.backward(p, cache, fmap, ((prob - ytr[b]) * weight[b] / len(b)).astype(np.float32), keep)
            steps += 1
            decay = .5 * (1 + np.cos(np.pi * steps / total))
            for k in p:
                lr = (3e-4 if k.startswith("head") else 3e-5) * (.1 + .9 * decay)
                m[k] = .9 * m[k] + .1 * g[k]
                v[k] = .999 * v[k] + .001 * g[k] * g[k]
                update = lr * (m[k] / (1 - .9 ** steps)) / (np.sqrt(v[k] / (1 - .999 ** steps)) + 1e-8)
                wd = lr * .01 * p[k] if k.endswith(".w") else 0
                p[k] = (p[k] - update - wd).astype(np.float32)
        pv = predict(p, X["val"])
        row = dict(epoch=epoch, train_loss=float(np.mean(losses)), val_loss=bce(y[idx["val"]], pv),
                   val_accuracy=float(((pv >= .5) == y[idx["val"]]).mean()))
        history.append(row)
        print(row, f"{time.time() - t0:.0f}s", flush=True)
        if row["val_loss"] < best[0]:
            best = (row["val_loss"], {k: np.copy(a) for k, a in p.items()}, epoch)
    p = best[1]
    np.savez(C.MODELS / "tail_params.npz", **p)
    ft = {s: predict(p, X[s]) for s in ("val", "test")}
    np.savez(C.WORK / "probs.npz", frozen_val=frozen["val"], frozen_test=frozen["test"], val=ft["val"], test=ft["test"])
    (C.REPORTS / "history.json").write_text(json.dumps(dict(best_epoch=best[2], views=VIEWS, history=history), indent=2))
    export(p, trunk, metrics.choose_threshold(y[idx["val"]], ft["val"]))

def export(p, trunk, threshold):
    """Full model: data -> probability + 7x7 class-activation map."""
    ops = trunk.ops + tail.to_ops(p, trunk.tail_ops)
    nodes, inits = onnxio.conv_nodes(ops)
    feat = ops[-1]["out"]
    inits["head.w"] = p["head.w"].reshape(1, 1280, 1, 1).astype(np.float32)
    inits["head.b"] = np.array([p["head.b"]], np.float32)
    nodes += [onnxio.node("Conv", [feat, "head.w", "head.b"], ["cam"], kernel_shape=[1, 1]),
              onnxio.node("GlobalAveragePool", ["cam"], ["logit"]),
              onnxio.node("Sigmoid", ["logit"], ["sig"]),
              onnxio.node("Flatten", ["sig"], ["probability"])]
    blob = onnxio.model(nodes, inits, [("data", ["N", 3, C.SIZE, C.SIZE])], [("probability", ["N", 1]), ("cam", ["N", 1, 7, 7])])
    (C.MODELS / "casting_qc.onnx").write_bytes(blob)
    (C.MODELS / "model.json").write_text(json.dumps(dict(threshold=threshold, size=C.SIZE, mean_bgr=C.MEAN, scale=C.SCALE,
                                                         classes=C.CLASSES, backbone="MobileNetV2 (ImageNet)"), indent=2))
    print("threshold", threshold)

if __name__ == "__main__":
    main()
