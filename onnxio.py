"""Tiny ONNX writer (protobuf wire format) so no `onnx` package is required."""
import numpy as np
import onnxruntime as ort

def _v(n):
    out = bytearray()
    while True:
        out.append(n & 127 | (128 if n > 127 else 0))
        n >>= 7
        if not n:
            return bytes(out)
def _int(f, n): return _v(f << 3) + _v(n)
def _msg(f, b): return _v(f << 3 | 2) + _v(len(b)) + b
def _str(f, s): return _msg(f, s.encode())

def tensor(name, a):
    a = np.ascontiguousarray(a)
    dtype = {np.float32: 1, np.int64: 7}[a.dtype.type]
    return b"".join(_int(1, d) for d in a.shape) + _int(2, dtype) + _str(8, name) + _msg(9, a.tobytes())

def node(op, inputs, outputs, **attrs):
    b = b"".join(_str(1, i) for i in inputs) + b"".join(_str(2, o) for o in outputs) + _str(4, op)
    for k, v in attrs.items():
        if isinstance(v, (list, tuple)):
            a = _str(1, k) + b"".join(_int(8, i) for i in v) + _int(20, 7)
        else:
            a = _str(1, k) + _int(3, v) + _int(20, 2)
        b += _msg(5, a)
    return b

def value(name, shape):
    dims = b"".join(_msg(1, _str(2, d) if isinstance(d, str) else _int(1, d)) for d in shape)
    return _str(1, name) + _msg(2, _msg(1, _int(1, 1) + _msg(2, dims)))

def model(nodes, inits, inputs, outputs):
    g = b"".join(_msg(1, n) for n in nodes) + _str(2, "casting_qc")
    g += b"".join(_msg(5, tensor(k, v)) for k, v in inits.items())
    g += b"".join(_msg(11, value(*i)) for i in inputs) + b"".join(_msg(12, value(*o)) for o in outputs)
    return _int(1, 8) + _str(2, "casting-qc") + _msg(7, g) + _msg(8, _int(2, 13))

def conv_nodes(ops):
    nodes, inits = [], {}
    for o in ops:
        if o["op"] == "add":
            nodes.append(node("Add", [o["src"], o["src2"]], [o["out"]]))
            continue
        n = o["name"]
        inits[n + ".w"], inits[n + ".b"] = o["w"], o["b"]
        out = o["out"] + ("_lin" if o["relu"] else "")
        k = o["w"].shape[-1]
        nodes.append(node("Conv", [o["src"], n + ".w", n + ".b"], [out], kernel_shape=[k, k],
                          strides=[o["s"]] * 2, pads=[o["p"]] * 4, group=o["g"]))
        if o["relu"]:
            nodes.append(node("Relu", [out], [o["out"]]))
    return nodes, inits

def session(blob):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    return ort.InferenceSession(blob, so, providers=["CPUExecutionProvider"])
