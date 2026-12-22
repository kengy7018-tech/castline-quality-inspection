"""The fine-tuned part of the network, with hand-written forward and backward passes (NHWC).

last inverted-residual block (expand 1x1 -> depthwise 3x3 -> project 1x1) -> conv 1x1 (1280) -> GAP -> linear
"""
import numpy as np

NAMES = ("expand", "depth", "project", "last")

def init(tail_ops, head_w, head_b):
    p = {}
    for name, o in zip(NAMES, tail_ops):
        w = o["w"]
        p[name + ".w"] = (w[:, 0] if name == "depth" else w[:, :, 0, 0].T).astype(np.float32).copy()  # depth: (C,3,3); 1x1: (in,out)
        p[name + ".b"] = o["b"].copy()
    p["head.w"], p["head.b"] = head_w.astype(np.float32).copy(), np.float32(head_b)
    return p

def _depthwise(x, w):
    pad = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    n, h, wd, _ = x.shape
    out = np.zeros_like(x)
    for i in range(3):
        for j in range(3):
            out += pad[:, i:i + h, j:j + wd] * w[:, i, j]
    return out, pad

def forward(p, x, cache=False):
    """x: (N,7,7,160) -> logits (N,), feature map (N,7,7,1280)."""
    a1 = x @ p["expand.w"] + p["expand.b"]
    h1 = np.maximum(a1, 0)
    a2, pad = _depthwise(h1, p["depth.w"])
    a2 = a2 + p["depth.b"]
    h2 = np.maximum(a2, 0)
    a3 = h2 @ p["project.w"] + p["project.b"]
    a4 = a3 @ p["last.w"] + p["last.b"]
    fmap = np.maximum(a4, 0)
    z = fmap.mean((1, 2)) @ p["head.w"] + p["head.b"]
    return (z, fmap, (x, a1, h1, pad, a2, h2, a3, a4)) if cache else (z, fmap)

def backward(p, c, fmap, dz, keep):
    """dz: dLoss/dlogit (N,). keep: dropout mask on pooled features."""
    x, a1, h1, pad, a2, h2, a3, a4 = c
    n, h, w, _ = fmap.shape
    pooled = fmap.mean((1, 2)) * keep
    g = {"head.w": pooled.T @ dz, "head.b": dz.sum()}
    d4 = ((dz[:, None] * p["head.w"] * keep) / (h * w))[:, None, None, :] * (a4 > 0)
    flat = lambda t: t.reshape(-1, t.shape[-1])
    g["last.w"], g["last.b"] = flat(a3).T @ flat(d4), d4.sum((0, 1, 2))
    d3 = d4 @ p["last.w"].T
    g["project.w"], g["project.b"] = flat(h2).T @ flat(d3), d3.sum((0, 1, 2))
    d2 = (d3 @ p["project.w"].T) * (a2 > 0)
    g["depth.b"] = d2.sum((0, 1, 2))
    g["depth.w"] = np.zeros_like(p["depth.w"])
    dpad = np.zeros_like(pad)
    for i in range(3):
        for j in range(3):
            g["depth.w"][:, i, j] = (pad[:, i:i + h, j:j + w] * d2).sum((0, 1, 2))
            dpad[:, i:i + h, j:j + w] += d2 * p["depth.w"][:, i, j]
    d1 = dpad[:, 1:-1, 1:-1] * (a1 > 0)
    g["expand.w"], g["expand.b"] = flat(x).T @ flat(d1), d1.sum((0, 1, 2))
    return g

def to_ops(p, tail_ops):
    """Write trained parameters back into the fused-op format."""
    out = []
    for name, o in zip(NAMES, tail_ops):
        w = p[name + ".w"]
        w = w[:, None] if name == "depth" else w.T[:, :, None, None]
        out.append({**o, "w": np.ascontiguousarray(w, np.float32), "b": p[name + ".b"].astype(np.float32)})
    return out
