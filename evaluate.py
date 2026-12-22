"""python -m qc.evaluate  -> test metrics, shortcut probes, errors, robustness, guard, figures."""
import json, time
import cv2, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, precision_recall_curve
from . import config as C, data, metrics
from .infer import Inspector, overlay

def corners(g, k=36):
    return np.concatenate([g[:k, :k].ravel(), g[:k, -k:].ravel(), g[-k:, :k].ravel(), g[-k:, -k:].ravel()])

def flatten_background(g):
    """Replace everything outside the part with a constant grey (tests background reliance)."""
    edges = cv2.Canny(cv2.GaussianBlur(g, (5, 5), 0), 40, 120)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnt = max(cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=lambda c: cv2.contourArea(cv2.convexHull(c)))
    mask = np.zeros_like(g)
    cv2.drawContours(mask, [cv2.convexHull(cnt)], -1, 255, -1)
    mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
    return np.where(mask > 0, g, 170).astype(np.uint8)

def rotate(g, a):
    return cv2.warpAffine(g, cv2.getRotationMatrix2D((112, 112), a, 1), (224, 224), borderMode=cv2.BORDER_REPLICATE)
def clip(a): return np.clip(a, 0, 255).astype(np.uint8)

def stresses(rng):
    return {
        "clean": lambda g: g,
        "rotate 37°": lambda g: rotate(g, 37),
        "brightness +50": lambda g: clip(g.astype(float) + 50),
        "brightness -50": lambda g: clip(g.astype(float) - 50),
        "low contrast x0.5": lambda g: clip((g.astype(float) - 128) * .5 + 128),
        "blur σ=1.5": lambda g: cv2.GaussianBlur(g, (0, 0), 1.5),
        "blur σ=3": lambda g: cv2.GaussianBlur(g, (0, 0), 3),
        "noise σ=15": lambda g: clip(g + rng.normal(0, 15, g.shape)),
        "half resolution": lambda g: cv2.resize(cv2.resize(g, (112, 112), interpolation=cv2.INTER_AREA), (224, 224)),
        "shift 12%": lambda g: cv2.warpAffine(g, np.float32([[1, 0, 27], [0, 1, 0]]), (224, 224), borderMode=cv2.BORDER_REPLICATE),
        "background flattened": flatten_background,
    }

def main():
    rng = np.random.default_rng(C.SEED)
    d = np.load(C.WORK / "data.npz")
    imgs, y, split, files = d["images"], d["labels"], d["split"], d["files"]
    pr = np.load(C.WORK / "probs.npz")
    tr, va, te = (np.nonzero(split == s)[0] for s in ("train", "val", "test"))
    yv, yt = y[va], y[te]
    R = {}

    # ---- model comparison (threshold always chosen on validation) ----
    def baseline(feat):
        X = np.stack([feat(g) for g in imgs]).astype(np.float32) / 255
        m = LogisticRegression(C=.05, max_iter=5000).fit(X[tr], y[tr])
        return m.predict_proba(X[va])[:, 1], m.predict_proba(X[te])[:, 1]
    models = {
        "Background corners only (shortcut probe)": baseline(corners),
        "24x24 pixels + logistic regression": baseline(lambda g: cv2.resize(g, (24, 24), interpolation=cv2.INTER_AREA).ravel()),
        "MobileNetV2 frozen + linear head": (pr["frozen_val"], pr["frozen_test"]),
        "MobileNetV2 fine-tuned (deployed)": (pr["val"], pr["test"]),
    }
    R["models"] = {k: metrics.summary(yt, pt, metrics.choose_threshold(yv, pv)) for k, (pv, pt) in models.items()}

    insp = Inspector()
    t = insp.meta["threshold"]
    pt, cams = insp.raw(list(imgs[te]))
    R["onnx_vs_training_max_diff"] = float(np.abs(pt - pr["test"]).max())
    main_ = R["test"] = metrics.summary(yt, pt, t)
    main_["recall_ci95"] = metrics.wilson(main_["tp"], main_["tp"] + main_["fn"])
    main_["specificity_ci95"] = metrics.wilson(main_["tn"], main_["tn"] + main_["fp"])
    main_["accuracy_ci95"] = metrics.wilson(main_["tp"] + main_["tn"], len(yt))
    R["val"] = metrics.summary(yv, pr["val"], t)
    lo, hi = insp.meta.get("review_band", (.2, .8))
    auto = (pt < lo) | (pt > hi)
    R["review_band"] = dict(band=[lo, hi], sent_to_human=int((~auto).sum()), automatic=metrics.at_threshold(yt[auto], pt[auto], t))

    # ---- slice: light vs dark background (possible confound) ----
    bg = np.array([np.median(corners(g)) for g in imgs])
    cut = float(np.median(bg[tr]))
    R["slices"] = {}
    for name, m in (("darker background", bg[te] <= cut), ("lighter background", bg[te] > cut)):
        R["slices"][name] = dict(metrics.at_threshold(yt[m], pt[m], t), n=int(m.sum()), defective=int(yt[m].sum()))
    R["train_median_background_by_class"] = {c: float(np.median(bg[tr][y[tr] == i])) for i, c in enumerate(C.CLASSES)}

    # ---- robustness ----
    R["robustness"] = {}
    for name, fn in stresses(rng).items():
        ps = insp.raw([fn(g) for g in imgs[te]])[0]
        R["robustness"][name] = metrics.at_threshold(yt, ps, t)

    # ---- out-of-distribution guard: nearest training thumbnail ----
    th = data.thumbs(list(imgs[tr]))
    val_sim = (data.thumbs(list(imgs[va])) @ th.T).max(1)
    min_sim = float(val_sim.min() - .05)
    np.savez_compressed(C.MODELS / "guard.npz", thumbs=th.astype(np.float16), min_similarity=min_sim)
    test_sim = (data.thumbs(list(imgs[te])) @ th.T).max(1)
    probes = {"random noise": rng.integers(0, 256, (224, 224)).astype(np.uint8),
              "horizontal gradient": np.tile(np.arange(224, dtype=np.uint8), (224, 1)),
              "checkerboard": (np.indices((224, 224)) // 16).sum(0).astype(np.uint8) % 2 * 255}
    cat = C.WEIGHTS / "cat.jpg"
    if cat.exists():
        probes["photo of a cat"] = data.to_size(data.load_gray(cat))
    R["guard"] = dict(min_similarity=min_sim, test_parts_wrongly_flagged=int((test_sim < min_sim).sum()),
                      rejected={k: bool((th @ data.thumbs([v])[0]).max() < min_sim) for k, v in probes.items()})

    # ---- latency ----
    ms = []
    for g in imgs[te][:60]:
        t0 = time.perf_counter(); insp.raw([g]); ms.append((time.perf_counter() - t0) * 1000)
    R["latency_ms"] = dict(median=float(np.median(ms)), p95=float(np.percentile(ms, 95)))

    # ---- leakage sensitivity: test parts that resemble nothing in train ----
    R["dissimilar_subsets"] = {str(c): dict(n=int((test_sim < c).sum()), accuracy=float(((pt >= t) == yt)[test_sim < c].mean()))
                               for c in (.90, .95)}

    # ---- misclassification cases from every source, for analysis and the app ----
    cases, kept = [], []
    def add(source, i, img, prob, t_used):
        cases.append(dict(source=source, file=str(files[i]), truth=C.CLASSES[y[i]], probability=float(prob), threshold=float(t_used),
                          type="false alarm" if y[i] == 0 else "missed defect", background=float(bg[i])))
        kept.append(img)
    for source, idx, probs, thr in (("validation, deployed model", va, pr["val"], t),
                                    ("test, frozen-backbone model", te, pr["frozen_test"], R["models"]["MobileNetV2 frozen + linear head"]["threshold"])):
        for k in np.nonzero((probs >= thr) != y[idx])[0]:
            add(source, idx[k], imgs[idx[k]], probs[k], thr)
    srng = np.random.default_rng(C.SEED)
    for name, fn in stresses(srng).items():
        batch = [fn(g) for g in imgs[te]]
        ps = insp.raw(batch)[0]
        bad = np.nonzero((ps >= t) != yt)[0]
        bad = bad[np.argsort(-np.abs(ps[bad] - t))]
        picks = list(bad[yt[bad] == 1][:2]) + list(bad[yt[bad] == 0][:2])
        for k in picks:
            add("stress: " + name, te[k], batch[k], ps[k], t)
    R["error_cases"] = cases
    np.savez_compressed(C.WORK / "error_images.npz", images=np.stack(kept))
    error_figure(insp, cases, kept)

    wrong = np.nonzero((pt >= t) != yt)[0]
    R["errors"] = [dict(file=str(files[te][i]), truth=C.CLASSES[yt[i]], probability=float(pt[i]),
                        type="false alarm" if yt[i] == 0 else "missed defect", background=float(bg[te][i])) for i in wrong]
    np.savez(C.WORK / "test_outputs.npz", probs=pt, cams=cams, index=te, sim=test_sim)
    (C.REPORTS / "metrics.json").write_text(json.dumps(R, indent=2))
    figures(R, yt, pt, cams, imgs[te], t)
    print(json.dumps({k: R[k] for k in ("test", "review_band", "slices", "guard", "latency_ms", "errors", "onnx_vs_training_max_diff")}, indent=1))
    for k, v in {**R["models"], **R["robustness"]}.items():
        print(f"{k:45s} acc {v['accuracy']:.3f} rec {v['recall']:.3f} fp {v['fp']} fn {v['fn']}")

def figures(R, yt, pt, cams, imgs, t):
    F = C.REPORTS / "figures"
    plt.rcParams.update({"figure.dpi": 140, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    m = R["test"]
    fig, ax = plt.subplots(1, 3, figsize=(10, 3))
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    ax[0].imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax[0].text(j, i, cm[i, j], ha="center", va="center", fontsize=16, color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax[0].set(xticks=[0, 1], yticks=[0, 1], xticklabels=C.CLASSES, yticklabels=C.CLASSES, xlabel="predicted", ylabel="actual", title="Test confusion matrix")
    f, tp, _ = roc_curve(yt, pt); ax[1].plot(f, tp); ax[1].set(title=f"ROC (AUC {m['roc_auc']:.4f})", xlabel="false alarm rate", ylabel="recall")
    pr, rc, _ = precision_recall_curve(yt, pt); ax[2].plot(rc, pr); ax[2].set(title=f"Precision-recall (AP {m['pr_auc']:.4f})", xlabel="recall", ylabel="precision")
    fig.tight_layout(); fig.savefig(F / "test_curves.png"); plt.close(fig)

    h = json.loads((C.REPORTS / "history.json").read_text())["history"]
    fig, ax = plt.subplots(figsize=(5, 3))
    for k, lab in (("train_loss", "train"), ("val_loss", "validation")):
        ax.plot([r["epoch"] for r in h], [r[k] for r in h], marker="o", label=lab)
    ax.set(xlabel="fine-tuning epoch", ylabel="log loss", title="Fine-tuning history"); ax.legend(); fig.tight_layout(); fig.savefig(F / "history.png"); plt.close(fig)

    names = list(R["robustness"])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(names, [R["robustness"][n]["recall"] for n in names], height=.4, label="recall (defects caught)")
    ax.barh(np.arange(len(names)) + .4, [R["robustness"][n]["specificity"] for n in names], height=.4, label="specificity (good parts passed)")
    ax.invert_yaxis(); ax.set(xlim=(0, 1.02), title="Stress test on the test set"); ax.legend(loc="lower left"); fig.tight_layout(); fig.savefig(F / "robustness.png"); plt.close(fig)


def error_figure(insp, cases, kept):
    base = [i for i, c in enumerate(cases) if not c["source"].startswith("stress")]
    stress = [i for i, c in enumerate(cases) if c["source"].startswith("stress")]
    show = base[:4] + [i for i in stress if cases[i]["type"] == "missed defect"][:4]
    show += [i for i in stress if i not in show][:8 - len(show)]
    cams = insp.raw([kept[i] for i in show])[1]
    fig, ax = plt.subplots(2, len(show), figsize=(1.9 * len(show), 4.8), squeeze=False)
    for col, (i, cam) in enumerate(zip(show, cams)):
        c = cases[i]
        ax[0, col].imshow(kept[i], cmap="gray", vmin=0, vmax=255); ax[1, col].imshow(overlay(kept[i], cam)[..., ::-1])
        ax[0, col].set_title(f"{c['type'].upper()}\n{c['source'].replace(', ', chr(10))}\np={c['probability']:.3f} t={c['threshold']:.2f}", fontsize=7)
        ax[0, col].axis("off"); ax[1, col].axis("off")
    fig.suptitle("Misclassified examples (bottom: deployed model's class activation map)")
    fig.tight_layout(); fig.savefig(C.REPORTS / "figures" / "errors.png"); plt.close(fig)

if __name__ == "__main__":
    main()
