"use strict";
const $ = (s) => document.querySelector(s), $$ = (s) => [...document.querySelectorAll(s)];
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const pct = (v, d = 1) => (100 * v).toFixed(d) + "%";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let D, atlas, guard, worker, jobs = new Map(), jobId = 0, threshold;

/* ---------- model ---------- */
function infer(gray) {
  return new Promise((res) => { const id = ++jobId; jobs.set(id, res); worker.postMessage({ type: "run", id, gray }); });
}
function similarity(gray) { // nearest training thumbnail (unfamiliar-image guard)
  const t = new Float32Array(4096);
  for (let y = 0; y < 224; y++) for (let x = 0; x < 224; x++) {
    // area-average 224 -> 64
    const x0 = x * 64 / 224, y0 = y * 64 / 224, x1 = (x + 1) * 64 / 224, y1 = (y + 1) * 64 / 224;
    for (let j = Math.floor(y0); j < Math.ceil(y1); j++) for (let i = Math.floor(x0); i < Math.ceil(x1); i++)
      t[j * 64 + i] += gray[y * 224 + x] * (Math.min(x1, i + 1) - Math.max(x0, i)) * (Math.min(y1, j + 1) - Math.max(y0, j));
  }
  const mean = t.reduce((a, b) => a + b, 0) / 4096;
  let norm = 0;
  for (let i = 0; i < 4096; i++) { t[i] -= mean; norm += t[i] * t[i]; }
  norm = Math.sqrt(norm) || 1;
  let best = -1;
  for (let k = 0; k < D.guard.n; k++) {
    let s = 0; const o = k * 4096;
    for (let i = 0; i < 4096; i++) s += t[i] * guard[o + i];
    best = Math.max(best, s / 512 / norm);
  }
  return best;
}
function judge(p, sim) {
  if (sim < D.guard.min) return { label: "REVIEW", cls: "warn", why: "unfamiliar image, unlike any training part" };
  if (p >= D.review[0] && p <= D.review[1]) return { label: "REVIEW", cls: "warn", why: "score in the uncertain band" };
  return p >= threshold ? { label: "DEFECTIVE", cls: "bad", why: "score above threshold" } : { label: "ACCEPTABLE", cls: "ok", why: "score below threshold" };
}

/* ---------- images ---------- */
function tile(i) {
  const c = el("canvas"); c.width = c.height = 224;
  const x = c.getContext("2d", { willReadFrequently: true });
  x.drawImage(atlas, (i % D.cols) * 224, Math.floor(i / D.cols) * 224, 224, 224, 0, 0, 224, 224);
  return c;
}
function grayOf(canvas) {
  const d = canvas.getContext("2d").getImageData(0, 0, 224, 224).data, g = new Uint8Array(224 * 224);
  for (let i = 0; i < g.length; i++) g[i] = Math.round(.299 * d[4 * i] + .587 * d[4 * i + 1] + .114 * d[4 * i + 2]);
  return g;
}
function turbo(v) {
  const c = (a, b, d) => Math.max(0, Math.min(255, 255 * (1.5 - Math.abs(4 * v - a))));
  return [c(3), c(2), c(1)];
}
function paint(canvas, gray, cam, alpha) {
  const small = el("canvas"); small.width = small.height = 224;
  const sx = small.getContext("2d"), img = sx.createImageData(224, 224);
  const top = cam ? Math.max(2, ...cam) : 1;
  for (let y = 0; y < 224; y++) for (let x = 0; x < 224; x++) {
    let h = 0;
    if (cam && alpha) {
      const u = Math.min(6, Math.max(0, (x + .5) / 32 - .5)), v = Math.min(6, Math.max(0, (y + .5) / 32 - .5));
      const i = Math.floor(u), j = Math.floor(v), i2 = Math.min(6, i + 1), j2 = Math.min(6, j + 1), a = u - i, b = v - j;
      h = (cam[j * 7 + i] * (1 - a) + cam[j * 7 + i2] * a) * (1 - b) + (cam[j2 * 7 + i] * (1 - a) + cam[j2 * 7 + i2] * a) * b;
      h = Math.max(0, h / top);
    }
    const col = turbo(h), k = y * 224 + x, m = alpha * h;
    for (let c = 0; c < 3; c++) img.data[4 * k + c] = gray[k] * (1 - m) + col[c] * m;
    img.data[4 * k + 3] = 255;
  }
  sx.putImageData(img, 0, 0);
  const ctx = canvas.getContext("2d"); ctx.drawImage(small, 0, 0, canvas.width, canvas.height);
}

/* ---------- conveyor ---------- */
const line = { running: false, busy: false, parts: [], n: 0, ok: 0, bad: 0, rev: 0, agree: 0, decided: 0 };
function slot(i) { const w = $("#belt").clientWidth; return w / 2 - 75 + i * Math.min(190, w / 2.6); } // i=0 is under the camera
function newPart(pos) {
  const item = D.test[Math.floor(Math.random() * D.test.length)];
  const b = el("button", "part"); b.title = "Open in inspect bench"; b.setAttribute("aria-label", "Open part in inspect bench");
  const c = tile(item.t); b.append(c); b.style.left = slot(pos) + "px";
  b.onclick = () => { openBench(grayOf(c), item); };
  $("#belt").append(b);
  return { el: b, gray: grayOf(c), item, pos };
}
function fillBelt() { $("#belt").textContent = ""; line.parts = [-3, -2, -1].map(newPart); }
async function advance() {
  if (line.busy || !worker) return;
  line.busy = true; $("#step").disabled = true;
  const dur = [0, 900, 600, 350, 150][+$("#speed").value];
  line.parts.forEach((p) => { p.pos++; p.el.style.setProperty("--t", dur + "ms"); p.el.style.left = slot(p.pos) + "px"; });
  line.parts.push(newPart(-3));
  line.parts = line.parts.filter((p) => { if (p.pos > 3) { p.el.remove(); return false; } return true; });
  await sleep(dur);
  const part = line.parts.find((p) => p.pos === 0);
  if (part) {
    $("#beam").classList.add("scan");
    const r = await infer(part.gray), v = judge(r.p, similarity(part.gray));
    $("#beam").classList.remove("scan");
    part.el.classList.add(v.cls);
    line.n++; line[v.label === "REVIEW" ? "rev" : v.label === "DEFECTIVE" ? "bad" : "ok"]++;
    if (v.label !== "REVIEW") { line.decided++; line.agree += (v.label === "DEFECTIVE") === !!part.item.y; }
    const verdict = $("#verdict"); verdict.textContent = `${v.label} · P(defect) ${pct(r.p)}`; verdict.className = "verdict t-" + v.cls;
    $("#cInspected").textContent = line.n; $("#cOk").textContent = line.ok; $("#cBad").textContent = line.bad; $("#cRev").textContent = line.rev;
    $("#cAgree").textContent = line.decided ? `${line.agree}/${line.decided}` : "–"; $("#cMs").textContent = Math.round(r.ms);
    const tr = el("tr");
    [line.n, part.item.f, pct(r.p), v.label, part.item.y ? "defective" : "ok"].forEach((t, i) => tr.append(el("td", i === 3 ? "t-" + v.cls : "", t)));
    if (line.n === 1) $("#log").textContent = "";
    $("#log").prepend(tr);
    while ($("#log").children.length > 8) $("#log").lastChild.remove();
    await sleep(dur * .7);
  }
  line.busy = false; $("#step").disabled = false;
}
async function runLine() {
  line.running = !line.running;
  $("#run").textContent = line.running ? "Pause line" : "Start line";
  while (line.running) { await advance(); await sleep(30); }
}

/* ---------- inspect bench ---------- */
const bench = { gray: null, item: null, cam: null, seq: 0, out: null };
const stress = () => Object.fromEntries($$("[data-s]").map((i) => [i.dataset.s, +i.value]));
function distort(src, s) {
  let g = Float32Array.from(src);
  if (s.rot) {
    const out = new Float32Array(g.length), a = s.rot * Math.PI / 180, cs = Math.cos(a), sn = Math.sin(a);
    const at = (x, y) => g[Math.min(223, Math.max(0, y)) * 224 + Math.min(223, Math.max(0, x))];
    for (let y = 0; y < 224; y++) for (let x = 0; x < 224; x++) {
      const u = cs * (x - 112) - sn * (y - 112) + 112, v = sn * (x - 112) + cs * (y - 112) + 112, i = Math.floor(u), j = Math.floor(v), p = u - i, q = v - j;
      out[y * 224 + x] = (at(i, j) * (1 - p) + at(i + 1, j) * p) * (1 - q) + (at(i, j + 1) * (1 - p) + at(i + 1, j + 1) * p) * q;
    }
    g = out;
  }
  if (s.blur) {
    const sig = s.blur / 10, r = Math.ceil(3 * sig), k = [];
    for (let i = -r; i <= r; i++) k.push(Math.exp(-i * i / (2 * sig * sig)));
    const sum = k.reduce((a, b) => a + b);
    for (const [dx, dy] of [[1, 0], [0, 1]]) {
      const out = new Float32Array(g.length);
      for (let y = 0; y < 224; y++) for (let x = 0; x < 224; x++) {
        let v = 0;
        for (let i = -r; i <= r; i++) v += k[i + r] * g[Math.min(223, Math.max(0, y + i * dy)) * 224 + Math.min(223, Math.max(0, x + i * dx))];
        out[y * 224 + x] = v / sum;
      }
      g = out;
    }
  }
  const out = new Uint8Array(g.length);
  let seed = 7;
  const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  for (let i = 0; i < g.length; i++) {
    let v = (g[i] - 128) * s.contrast / 100 + 128 + s.bright;
    if (s.noise) v += s.noise * Math.sqrt(-2 * Math.log(rand())) * Math.cos(2 * Math.PI * rand());
    out[i] = Math.max(0, Math.min(255, Math.round(v)));
  }
  return out;
}
function drawBench() { if (bench.out) paint($("#view"), bench.out, bench.cam, $("#heat").value / 100); }
async function evaluateBench() {
  const s = stress();
  $$("[data-s]").forEach((i) => (i.nextElementSibling.textContent = i.dataset.s === "blur" ? (i.value / 10).toFixed(1) : i.dataset.s === "contrast" ? i.value + "%" : i.value));
  if (!bench.gray || !worker) return;
  const seq = ++bench.seq, g = distort(bench.gray, s), r = await infer(g);
  if (seq !== bench.seq) return;
  bench.out = g; bench.cam = r.cam; drawBench();
  const v = judge(r.p, similarity(g));
  $("#decision").textContent = v.label; $("#decision").className = "decision t-" + v.cls;
  $("#fill").style.width = pct(r.p); $("#mark").style.left = pct(threshold);
  const truth = bench.item ? `True label: ${bench.item.y ? "defective" : "ok"} (${bench.item.f})` : "Uploaded photo: no true label";
  $("#detail").textContent = `P(defect) ${pct(r.p, 2)} · threshold ${pct(threshold, 0)} · ${v.why} · ${Math.round(r.ms)} ms · ${truth}`;
}
let pending;
const debounce = () => { clearTimeout(pending); pending = setTimeout(evaluateBench, 120); };
function resetStress() { $$("[data-s]").forEach((i) => (i.value = i.defaultValue)); }
function openBench(gray, item) { bench.gray = gray; bench.item = item; resetStress(); show("bench"); evaluateBench(); }
function randomPart(y) { const pool = D.test.filter((t) => t.y === y), item = pool[Math.floor(Math.random() * pool.length)]; openBench(grayOf(tile(item.t)), item); }
async function loadFile(file) {
  if (!file) return;
  try {
    const bmp = await createImageBitmap(file), side = Math.min(bmp.width, bmp.height);
    let src = bmp, size = side, sx = (bmp.width - side) / 2, sy = (bmp.height - side) / 2;
    // halve repeatedly so large photos are area-averaged, not aliased
    while (size >= 448) { const c = el("canvas"); c.width = c.height = size >> 1; c.getContext("2d").drawImage(src, sx, sy, size, size, 0, 0, size >> 1, size >> 1); src = c; size >>= 1; sx = sy = 0; }
    const c = el("canvas"); c.width = c.height = 224; c.getContext("2d").drawImage(src, sx, sy, size, size, 0, 0, 224, 224);
    openBench(grayOf(c), null);
  } catch (e) { $("#drop").textContent = "That file could not be read as an image. Try a JPEG or PNG."; }
}

/* ---------- threshold studio ---------- */
function counts(t) {
  const c = { tp: 0, fp: 0, fn: 0, tn: 0 };
  D.test.forEach((d) => c[d.p >= t ? (d.y ? "tp" : "fp") : d.y ? "fn" : "tn"]++);
  return c;
}
function drawStudio() {
  const t = $("#thr").value / 100, c = counts(t), cv = $("#hist"), x = cv.getContext("2d"), W = cv.width, H = cv.height;
  x.clearRect(0, 0, W, H);
  const bins = [Array(40).fill(0), Array(40).fill(0)];
  D.test.forEach((d) => bins[d.y][Math.min(39, Math.floor(d.p * 40))]++);
  const max = Math.sqrt(Math.max(...bins.flat()));
  bins.forEach((b, y) => b.forEach((n, i) => {
    x.fillStyle = y ? "#ff5d5d" : "#3ddc97";
    const h = Math.sqrt(n) / max * (H - 70);
    x.fillRect(30 + i * (W - 60) / 40 + 2, H - 30 - h, (W - 60) / 40 - 4, h);
    if (n) { x.fillStyle = "#e8edf2"; x.font = "14px monospace"; x.textAlign = "center"; x.fillText(n, 30 + (i + .5) * (W - 60) / 40, H - 36 - h); }
  }));
  const tx = 30 + t * (W - 60);
  x.fillStyle = "#ffc53d"; x.fillRect(tx - 2, 20, 4, H - 50);
  x.font = "15px monospace"; x.textAlign = "left"; x.fillText("reject →", tx + 8, 32);
  x.fillStyle = "#94a3b5"; x.fillText("score 0 (good)", 30, H - 8); x.textAlign = "right"; x.fillText("score 1 (defective)", W - 30, H - 8);
  x.fillText("bar height: square-root scale · green = good part · red = defective", W - 30, 18);
  $("#thrOut").textContent = t.toFixed(2);
  const cm = $("#cm"); cm.textContent = "";
  const cell = (label, n, cls) => { const d = el("div", cls); if (n != null) d.append(el("b", "", n)); d.append(label); cm.append(d); };
  cell(""); cell("passed"); cell("rejected");
  cell("good part"); cell("correct pass", c.tn, "good"); cell("false alarm", c.fp, c.fp ? "wrong" : "");
  cell("defective part"); cell("missed defect", c.fn, c.fn ? "wrong" : ""); cell("caught", c.tp, "good");
  const rate = $("#rate").value / 100, miss = +$("#miss").value;
  $("#rateOut").textContent = pct(rate, 0); $("#missOut").textContent = miss + "×";
  const fnr = c.fn / (c.fn + c.tp), fpr = c.fp / (c.fp + c.tn);
  $("#cost").textContent = `${(1000 * (rate * fnr * miss + (1 - rate) * fpr)).toFixed(1)} units per 1,000 parts`;
}

/* ---------- error lab ---------- */
function buildErrors() {
  $("#errIntro").textContent = `On the ${D.test.length} clean test photos the deployed model made ${D.metrics.test.fp + D.metrics.test.fn} mistakes. These real mistakes come from the simpler frozen-backbone model and from stress-tested test photos. Click one to open it in the bench.`;
  const kinds = ["all", "missed defect", "false alarm"];
  kinds.forEach((k, i) => {
    const b = el("button", i ? "" : "on", k);
    b.onclick = () => { $$("#filters button").forEach((o) => o.classList.toggle("on", o === b)); draw(k); };
    $("#filters").append(b);
  });
  function draw(kind) {
    const g = $("#gallery"); g.textContent = "";
    D.cases.filter((c) => kind === "all" || c.type === kind).forEach((c) => {
      const b = el("button", "card"), img = tile(c.t);
      b.append(img, el("div", c.type === "missed defect" ? "t-bad" : "t-warn", c.type.toUpperCase()), el("div", "", c.source),
        el("div", "muted", `P(defect) ${pct(c.probability)} vs threshold ${pct(c.threshold, 0)}`), el("div", "muted", c.file));
      b.onclick = () => openBench(grayOf(img), { y: c.truth === "ok" ? 0 : 1, f: c.file });
      g.append(b);
    });
  }
  draw("all");
}

/* ---------- report ---------- */
function buildReport() {
  const R = D.metrics, A = D.audit, m = R.test, root = $("#reportBody");
  const h = (t, tag = "h2") => root.append(el(tag, "", t));
  const p = (t) => root.append(el("p", "", t));
  const table = (head, rows) => {
    const w = el("div", "scroll"), t = el("table"), tr = el("tr");
    head.forEach((c) => tr.append(el("th", "", c))); t.append(tr);
    rows.forEach((r) => { const x = el("tr"); r.forEach((c) => x.append(el("td", "", c))); t.append(x); });
    w.append(t); root.append(w);
  };
  const list = (items) => { const u = el("ul", "notes"); items.forEach((i) => u.append(el("li", "", i))); root.append(u); };
  h("Test results");
  p(`${m.n} held-out photos, threshold ${D.threshold.toFixed(2)} fixed on validation.`);
  table(["Metric", "Value", "95% interval"], [["Accuracy", pct(m.accuracy), m.accuracy_ci95.map((v) => pct(v)).join(" to ")], ["Recall (defects caught)", pct(m.recall), m.recall_ci95.map((v) => pct(v)).join(" to ")], ["Specificity (good parts passed)", pct(m.specificity), m.specificity_ci95.map((v) => pct(v)).join(" to ")], ["Precision", pct(m.precision), ""], ["ROC AUC", m.roc_auc.toFixed(4), ""]]);
  p("A perfect score on one small test set from one camera setup is an upper bound, not a promise. Expect lower numbers on a real line.");
  h("Model comparison");
  table(["Model", "Accuracy", "ROC AUC", "False alarms", "Missed"], Object.entries(R.models).map(([k, v]) => [k, pct(v.accuracy), v.roc_auc.toFixed(3), v.fp, v.fn]));
  h("Data and leakage controls");
  p(`${A.images} original 512×512 photos (${A.ok} good, ${A.defective} defective). The augmented 300×300 copy of this dataset was deliberately not used.`);
  list([`Near-identical burst shots were grouped (${A.images_in_multi_photo_groups} photos), and each group stays in one split.`,
    `A plain random split would have put a near-twin in training for ${A.naive_random_split_test_with_train_twin} of ${A.naive_random_split_test_size} test photos.`,
    "Split first, augment second: only training photos are augmented.", "Model choice and threshold use validation only.",
    `Test photos unlike anything in training (similarity below 0.90, n=${R.dissimilar_subsets["0.9"].n}) score ${pct(R.dissimilar_subsets["0.9"].accuracy)}.`]);
  table(["Split", "Good", "Defective"], Object.entries(A.split).map(([k, v]) => [k, v.ok, v.defective]));
  h("Method");
  list(["MobileNetV2 pretrained on ImageNet, input 224×224, grey repeated to three channels.",
    "Augmentation: flips, any rotation, small scale and shift, brightness, contrast, blur, noise.",
    `Stage 1 trains a linear head on frozen features. Stage 2 fine-tunes the last block and head with Adam. Best epoch: ${D.history.best_epoch} by validation loss.`]);
  h("Stress test on test photos");
  table(["Condition", "Accuracy", "Recall", "False alarms", "Missed"], Object.entries(R.robustness).map(([k, v]) => [k, pct(v.accuracy), pct(v.recall), v.fp, v.fn]));
  h("Deployment limitations");
  list([`Shortcut risk: the four image corners alone reach ROC AUC ${R.models["Background corners only (shortcut probe)"].roc_auc.toFixed(2)}, because background shade differs between classes. Fix the backdrop and lighting, then re-collect and re-test.`,
    "One product, one top view, one camera setup. Other parts, angles or the underside are not covered.",
    "No batch, date or part ID is published, so shots of one physical part may still be in different splits.",
    "Binary output only: it does not name or measure the defect, and tiny pinholes can vanish at 224 pixels.",
    "The unfamiliar-image guard catches gross errors such as noise or a wrong object, not subtle drift.",
    "Before use: run in shadow mode beside inspectors, confirm recall on a few hundred new defects, keep a human review route, log images and monitor score drift.",
    `Speed: median ${R.latency_ms.median.toFixed(0)} ms per image with ONNX Runtime on a 2-core server CPU. Browser speed is shown on the Line tab.`,
    "Data licence is CC BY-NC-ND 4.0 (Ravirajsinh Dabhi, Kaggle): non-commercial use only. A commercial system needs its own images."]);
}

/* ---------- start ---------- */
function show(id) {
  $$(".tab").forEach((t) => t.classList.toggle("on", t.id === id));
  $$("nav button").forEach((b) => b.classList.toggle("on", b.dataset.tab === id));
  if (id !== "line" && line.running) runLine();
}
async function get(url, kind) { const r = await fetch(url); if (!r.ok) throw new Error(url + " " + r.status); return r[kind](); }
async function bytes(name) {
  const bin = atob((await get(`data/${name}.weights.json`, "json")).b64), out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out.buffer;
}
async function start() {
  D = await get("data/data.json", "json"); threshold = D.threshold;
  atlas = await createImageBitmap(await get("data/atlas.png", "blob"));
  guard = new Int8Array(await bytes("guard"));
  $("#thr").value = Math.round(threshold * 100);
  fillBelt(); buildErrors(); buildReport(); drawStudio();
  const model = await get("data/model.json", "json"), buffer = await bytes("model");
  worker = new Worker("engine.js");
  await new Promise((res, rej) => {
    worker.onerror = rej;
    worker.onmessage = (e) => { if (e.data.type === "ready") res(); else { jobs.get(e.data.id)(e.data); jobs.delete(e.data.id); } };
    worker.postMessage({ type: "init", model, buffer }, [buffer]);
  });
  $("#lamp").classList.add("ready"); $("#status").textContent = "Model ready · runs on this device";
  const item = D.test.find((t) => t.y === 1); bench.gray = grayOf(tile(item.t)); bench.item = item; evaluateBench();
}
$$("nav button").forEach((b) => (b.onclick = () => show(b.dataset.tab)));
$("#run").onclick = runLine;
$("#step").onclick = () => { if (!line.running) advance(); };
$("#reset").onclick = () => { Object.assign(line, { n: 0, ok: 0, bad: 0, rev: 0, agree: 0, decided: 0 }); ["cInspected", "cOk", "cBad", "cRev"].forEach((i) => ($("#" + i).textContent = 0)); $("#cAgree").textContent = "–"; $("#log").textContent = ""; };
$$("[data-pick]").forEach((b) => (b.onclick = () => D && randomPart(+b.dataset.pick)));
$$("[data-s]").forEach((i) => (i.oninput = debounce));
$("#clear").onclick = () => { resetStress(); evaluateBench(); };
$("#heat").oninput = drawBench;
$("#file").onchange = (e) => loadFile(e.target.files[0]);
const drop = $("#drop");
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); loadFile(e.dataTransfer.files[0]); };
["thr", "rate", "miss"].forEach((i) => ($("#" + i).oninput = () => D && drawStudio()));
start().catch((e) => { $("#status").textContent = "Could not load: " + (e.message || "worker failed") + ". Serve this folder over HTTP."; });
