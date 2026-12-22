"""Minimal reader for the pretrained MobileNetV2 (.prototxt + .caffemodel) -> list of fused ops."""
import re
import numpy as np
from . import config as C

def _varint(b, i):
    r = s = 0
    while True:
        r |= (b[i] & 127) << s
        s += 7
        i += 1
        if b[i - 1] < 128:
            return r, i

def _fields(b):
    i = 0
    while i < len(b):
        k, i = _varint(b, i)
        f, w = k >> 3, k & 7
        if w == 0:
            v, i = _varint(b, i)
        elif w == 2:
            n, i = _varint(b, i)
            v, i = b[i:i + n], i + n
        else:
            n = 4 if w == 5 else 8
            v, i = b[i:i + n], i + n
        yield f, w, v

def read_blobs(path):
    """NetParameter.layer(100) / layers(2) -> {name: [arrays]}."""
    out = {}
    for f, _, layer in _fields(memoryview(path.read_bytes())):
        if f not in (100, 2):
            continue
        name, blobs = None, []
        for g, _, v in _fields(layer):
            if g == (1 if f == 100 else 4):
                name = bytes(v).decode()
            elif g == (7 if f == 100 else 6):
                data = b"".join(bytes(x) for h, _, x in _fields(v) if h == 5)
                blobs.append(np.frombuffer(data, "<f4").copy())
        out[name] = blobs
    return out

def parse_layers(text):
    layers = []
    for chunk in re.split(r"\nlayer\s*\{", "\n" + text)[1:]:
        get = lambda k, d=None: (re.search(rf'\b{k}:\s*"?([\w/.\-]+)"?', chunk) or [None, d])[1]
        layers.append(dict(name=get("name"), type=get("type"), bottoms=re.findall(r'bottom:\s*"([^"]+)"', chunk),
                           top=re.findall(r'top:\s*"([^"]+)"', chunk)[0], out=int(get("num_output", 0)),
                           k=int(get("kernel_size", 1)), s=int(get("stride", 1)), p=int(get("pad", 0)), g=int(get("group", 1))))
    return layers

def load_backbone():
    """Ops up to the 1280-d feature map, BatchNorm and Scale folded into each convolution."""
    layers = parse_layers((C.WEIGHTS / "mobilenet_v2_deploy.prototxt").read_text())
    blobs = read_blobs(C.WEIGHTS / "mobilenet_v2.caffemodel")
    ops, alias, channels, pending = [], {"data": "data"}, {"data": 3}, None
    for l in layers:
        kind, src = l["type"], [alias[b] for b in l["bottoms"]]
        if l["name"] in ("pool6", "fc7", "prob"):
            break
        if kind == "Convolution":
            cin, out, g = channels[src[0]], l["out"], l["g"]
            w = blobs[l["name"]][0].reshape(out, cin // g, l["k"], l["k"])
            b = blobs[l["name"]][1] if len(blobs[l["name"]]) > 1 else np.zeros(out, np.float32)
            pending = dict(op="conv", name=l["name"], src=src[0], out=l["name"], w=w, b=b, s=l["s"], p=l["p"], g=g, relu=False)
            ops.append(pending)
            channels[l["name"]] = out
            alias[l["top"]] = l["name"]
        elif kind == "BatchNorm":
            mean, var, factor = blobs[l["name"]]
            mean, std = mean / factor[0], np.sqrt(var / factor[0] + 1e-5)
            pending["w"] = pending["w"] / std[:, None, None, None]
            pending["b"] = (pending["b"] - mean) / std
            alias[l["top"]] = pending["out"]
        elif kind == "Scale":
            gamma, beta = blobs[l["name"]]
            pending["w"] = pending["w"] * gamma[:, None, None, None]
            pending["b"] = pending["b"] * gamma + beta
        elif kind == "ReLU":
            pending["relu"] = True
            alias[l["top"]] = pending["out"]
        elif kind == "Eltwise":
            ops.append(dict(op="add", src=src[0], src2=src[1], out=l["name"]))
            channels[l["name"]] = channels[src[0]]
            alias[l["top"]] = l["name"]
    for o in ops:
        if o["op"] == "conv":
            o["w"], o["b"] = o["w"].astype(np.float32), o["b"].astype(np.float32)
    return ops
