// Small NHWC CNN runtime for the fused MobileNetV2 exported by qc/export_web.py.
// Works as a Web Worker in the browser and as a CommonJS module in Node (parity tests).
(function (root) {
  "use strict";
  function half(u) {
    const table = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) {
      const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
      table[h] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
    }
    const out = new Float32Array(u.length);
    for (let i = 0; i < u.length; i++) out[i] = table[u[i]];
    return out;
  }
  function conv(x, o, W) {
    const { k, s, p, g, cin, cout } = o, H = x.h;
    const oh = Math.floor((H + 2 * p - k) / s) + 1, y = new Float32Array(oh * oh * cout), d = x.d;
    for (let r = 0; r < oh; r++) for (let c = 0; c < oh; c++) {
      const oo = (r * oh + c) * cout;
      for (let i = 0; i < k; i++) {
        const ir = r * s - p + i; if (ir < 0 || ir >= H) continue;
        for (let j = 0; j < k; j++) {
          const ic = c * s - p + j; if (ic < 0 || ic >= H) continue;
          const io = (ir * H + ic) * cin;
          if (g > 1) {
            const wo = o.w + (i * k + j) * cin;
            for (let ch = 0; ch < cin; ch++) y[oo + ch] += d[io + ch] * W[wo + ch];
          } else {
            const wo = o.w + (i * k + j) * cin * cout;
            let ci = 0;
            for (; ci + 3 < cin; ci += 4) {
              const a = d[io + ci], b = d[io + ci + 1], e = d[io + ci + 2], f = d[io + ci + 3];
              if (a === 0 && b === 0 && e === 0 && f === 0) continue;
              const w0 = wo + ci * cout, w1 = w0 + cout, w2 = w1 + cout, w3 = w2 + cout;
              for (let q = 0; q < cout; q++) y[oo + q] += a * W[w0 + q] + b * W[w1 + q] + e * W[w2 + q] + f * W[w3 + q];
            }
            for (; ci < cin; ci++) {
              const a = d[io + ci]; if (a === 0) continue;
              const w0 = wo + ci * cout;
              for (let q = 0; q < cout; q++) y[oo + q] += a * W[w0 + q];
            }
          }
        }
      }
      for (let q = 0; q < cout; q++) {
        const v = y[oo + q] + W[o.b + q];
        y[oo + q] = o.relu && v < 0 ? 0 : v;
      }
    }
    return { d: y, h: oh };
  }
  function create(model, buffer) {
    const W = half(new Uint16Array(buffer));
    const last = {};
    model.spec.forEach((o, i) => { last[o.src] = i; if (o.src2) last[o.src2] = i; });
    return function run(gray) { // gray: Uint8Array 224*224 -> {p, cam[49]}
      const x = new Float32Array(224 * 224 * 3);
      for (let i = 0; i < 224 * 224; i++) for (let c = 0; c < 3; c++) x[i * 3 + c] = (gray[i] - model.mean[c]) * model.scale;
      const t = { data: { d: x, h: 224 } };
      let y;
      model.spec.forEach((o, i) => {
        if (o.op === "add") {
          const a = t[o.src], b = t[o.src2], d = new Float32Array(a.d.length);
          for (let n = 0; n < d.length; n++) d[n] = a.d[n] + b.d[n];
          y = { d, h: a.h };
        } else y = conv(t[o.src], o, W);
        t[o.out] = y;
        if (last[o.src] === i) delete t[o.src];
        if (o.src2 && last[o.src2] === i) delete t[o.src2];
      });
      const cells = y.h * y.h, C = y.d.length / cells, cam = new Float32Array(cells);
      let z = 0;
      for (let n = 0; n < cells; n++) {
        let v = model.head.b;
        for (let c = 0; c < C; c++) v += y.d[n * C + c] * W[model.head.w + c];
        cam[n] = v; z += v / cells;
      }
      return { p: 1 / (1 + Math.exp(-z)), cam };
    };
  }
  if (typeof module !== "undefined") module.exports = { create };
  else {
    let run;
    root.onmessage = (e) => {
      const m = e.data;
      if (m.type === "init") { run = create(m.model, m.buffer); root.postMessage({ type: "ready" }); }
      else {
        const t0 = performance.now(), r = run(m.gray);
        root.postMessage({ type: "result", id: m.id, p: r.p, cam: r.cam, ms: performance.now() - t0 });
      }
    };
  }
})(typeof self !== "undefined" ? self : this);
