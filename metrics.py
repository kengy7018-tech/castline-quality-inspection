import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

def at_threshold(y, p, t):
    y, pred = np.asarray(y), np.asarray(p) >= t
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    rec, prec = tp / max(tp + fn, 1), tp / max(tp + fp, 1)
    return dict(threshold=float(t), tp=tp, fp=fp, fn=fn, tn=tn, accuracy=(tp + tn) / len(y), recall=rec, precision=prec,
                specificity=tn / max(tn + fp, 1), f1=2 * prec * rec / max(prec + rec, 1e-12))

def choose_threshold(y, p, miss_cost=10.0):
    """Minimise miss_cost*FN + FP on validation; ties resolved at the middle of the best range."""
    grid = np.linspace(.01, .99, 99)
    cost = np.array([miss_cost * m["fn"] + m["fp"] for m in (at_threshold(y, p, t) for t in grid)])
    best = grid[cost == cost.min()]
    return float(best[len(best) // 2])

def summary(y, p, t):
    out = at_threshold(y, p, t)
    out.update(roc_auc=float(roc_auc_score(y, p)), pr_auc=float(average_precision_score(y, p)), n=len(y))
    return out

def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (float(max(c - h, 0)), float(min(c + h, 1)))
