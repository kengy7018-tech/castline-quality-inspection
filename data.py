"""Dataset index, near-duplicate grouping and group-aware stratified split."""
import hashlib, json
import cv2, numpy as np
from . import config as C

def load_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"unreadable image: {path}")
    return img

def to_size(gray):
    return gray if gray.shape == (C.SIZE, C.SIZE) else cv2.resize(gray, (C.SIZE, C.SIZE), interpolation=cv2.INTER_AREA)

def thumbs(images):
    x = np.array([cv2.resize(i, (64, 64), interpolation=cv2.INTER_AREA) for i in images], np.float32).reshape(len(images), -1)
    x -= x.mean(1, keepdims=True)
    return x / np.linalg.norm(x, axis=1, keepdims=True)

def group_ids(sim, threshold):
    """Union-find: photos linked by similarity >= threshold share a group."""
    parent = list(range(len(sim)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in zip(*np.nonzero(np.triu(sim >= threshold, 1))):
        parent[find(int(i))] = find(int(j))
    return np.array([find(i) for i in range(len(sim))])

def split_groups(groups, labels, seed=C.SEED, fractions=(("train", .70), ("val", .15), ("test", .15))):
    """Assign whole groups to splits, separately per class."""
    rng = np.random.default_rng(seed)
    out = np.empty(len(labels), dtype=object)
    for c in np.unique(labels):
        ids = np.unique(groups[labels == c])
        rng.shuffle(ids)
        ids = sorted(ids, key=lambda g: -(groups == g).sum())  # big groups first (stable)
        total = (labels == c).sum()
        have = {n: 0 for n, _ in fractions}
        for g in ids:
            members = np.nonzero(groups == g)[0]
            name = max(fractions, key=lambda f: f[1] * total - have[f[0]])[0]
            out[members] = name
            have[name] += len(members)
    return out

def build_index():
    files = sorted(C.DATA.glob("ok_front/*")) + sorted(C.DATA.glob("def_front/*"))
    if not files:
        raise SystemExit(f"No images under {C.DATA}. See README, 'Get the data'.")
    labels = np.array([int(f.parent.name == "def_front") for f in files])
    full = [load_gray(f) for f in files]
    md5 = [hashlib.md5(f.read_bytes()).hexdigest() for f in files]
    t = thumbs(full)
    sim = t @ t.T
    for i in range(len(files)):                      # exact copies are always linked
        for j in range(i + 1, len(files)):
            if md5[i] == md5[j]:
                sim[i, j] = 1.0
    groups = group_ids(sim, C.NEAR_DUP)
    split = split_groups(groups, labels)
    images = np.stack([to_size(g) for g in full])
    cross = sim.copy()
    cross[split[:, None] == split[None, :]] = -1
    audit = {
        "images": len(files), "ok": int((labels == 0).sum()), "defective": int(labels.sum()),
        "exact_duplicates": len(files) - len(set(md5)),
        "groups": int(len(np.unique(groups))),
        "images_in_multi_photo_groups": int(sum(n for n in np.bincount(groups) if n > 1)),
        "mixed_label_groups": int(sum(len(set(labels[groups == g])) > 1 for g in np.unique(groups))),
        "max_similarity_across_splits": float(cross.max()),
        "split": {s: {"ok": int(((split == s) & (labels == 0)).sum()), "defective": int(((split == s) & (labels == 1)).sum())}
                  for s in ("train", "val", "test")},
    }
    # how many test photos a naive random split would have contaminated with a near-twin in train
    rng = np.random.default_rng(C.SEED)
    naive = rng.permutation(len(files))
    te, tr = naive[:int(.15 * len(files))], naive[int(.30 * len(files)):]
    audit["naive_random_split_test_with_train_twin"] = int((sim[np.ix_(te, tr)].max(1) >= C.NEAR_DUP).sum())
    audit["naive_random_split_test_size"] = len(te)
    return dict(files=[f.name for f in files], images=images, labels=labels, groups=groups, split=split, audit=audit)
