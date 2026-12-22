// node tests/parity.js  -> browser engine vs. ONNX probabilities on test images (raw pixels from stdin).
const fs = require("fs"), path = require("path");
const { create } = require("../app/engine.js");
const dir = path.join(__dirname, "..", "app", "data");
const model = JSON.parse(fs.readFileSync(path.join(dir, "model.json")));
const bin = Buffer.from(JSON.parse(fs.readFileSync(path.join(dir, "model.weights.json"))).b64, "base64");
const run = create(model, bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.length));
const px = fs.readFileSync(0), n = px.length / 50176, out = [], t0 = Date.now();
for (let i = 0; i < n; i++) out.push(run(px.subarray(i * 50176, (i + 1) * 50176)).p);
console.log(JSON.stringify({ probs: out, ms: (Date.now() - t0) / n }));
