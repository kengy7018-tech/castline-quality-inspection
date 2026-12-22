"""Frozen trunk (all layers before the last block) run through ONNX Runtime."""
import numpy as np
from . import config as C, onnxio
from .caffe import load_backbone

def preprocess(grays):
    x = np.stack(grays).astype(np.float32)[:, None]
    return (x - np.array(C.MEAN, np.float32)[None, :, None, None]) * C.SCALE

def split_backbone():
    ops = load_backbone()
    convs = [i for i, o in enumerate(ops) if o["op"] == "conv"]
    cut = convs[-4]                       # first conv of the last inverted-residual block
    return ops[:cut], ops[cut:], ops[cut]["src"]

class Trunk:
    def __init__(self):
        self.ops, self.tail_ops, self.out = split_backbone()
        nodes, inits = onnxio.conv_nodes(self.ops)
        blob = onnxio.model(nodes, inits, [("data", ["N", 3, C.SIZE, C.SIZE])], [(self.out, ["N", 160, 7, 7])])
        self.sess = onnxio.session(blob)

    def __call__(self, grays, batch=32):
        chunks = [self.sess.run(None, {"data": preprocess(grays[i:i + batch])})[0] for i in range(0, len(grays), batch)]
        return np.concatenate(chunks).transpose(0, 2, 3, 1)   # NHWC
