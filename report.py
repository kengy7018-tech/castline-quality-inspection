"""python -m qc.report -> reports/MODEL_REPORT.md and .pdf, generated from the measured results."""
import base64, html, json, re
from . import config as C

def pct(v): return f"{100 * v:.1f}%"

def build():
    R = json.loads((C.REPORTS / "metrics.json").read_text())
    A = json.loads((C.REPORTS / "data_audit.json").read_text())
    H = json.loads((C.REPORTS / "history.json").read_text())
    m, models = R["test"], R["models"]
    corner = models["Background corners only (shortcut probe)"]["roc_auc"]
    ci = lambda k: f"{pct(R['test'][k][0])} to {pct(R['test'][k][1])}"
    table = lambda head, rows: "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])
    rb = R["review_band"]
    return f"""# Model report: casting quality inspection

## 1. Summary
A MobileNetV2 network, pretrained on ImageNet and fine-tuned on 910 photos of cast pump impellers, sorts parts into **acceptable** or **defective**. On {m['n']} held-out photos it made {m['fp']} false alarms and {m['fn']} missed defects. This is a single small test set from one camera setup, so read it as an upper bound. The data contains a background shortcut (section 7) that must be fixed before production use.

## 2. Data
Source: "Casting product image data for quality inspection", Ravirajsinh Dabhi, Kaggle (CC BY-NC-ND 4.0). We use the {A['images']} original 512x512 photos ({A['ok']} good, {A['defective']} defective), converted to grey and resized to 224x224. The augmented 300x300 copy shipped with the dataset is not used, because augmented twins of one photo can land in both train and test.

{table(['Split', 'Good', 'Defective'], [[k, v['ok'], v['defective']] for k, v in A['split'].items()])}

## 3. Leakage controls
- Exact duplicates (MD5): {A['exact_duplicates']}.
- Near-identical burst shots are linked (thumbnail correlation >= {C.NEAR_DUP}) and each group is kept in one split: {A['images_in_multi_photo_groups']} photos sit in multi-photo groups; {A['mixed_label_groups']} groups mix labels. Highest cross-split similarity: {A['max_similarity_across_splits']:.4f}.
- A plain random split would have given {A['naive_random_split_test_with_train_twin']} of {A['naive_random_split_test_size']} test photos a near-twin in training.
- Split before augmentation; only training photos are augmented.
- Head regularisation, epoch and threshold are chosen on validation only. Test is used for reporting.
- Sensitivity: accuracy on the {R['dissimilar_subsets']['0.9']['n']} test photos with similarity below 0.90 to every training photo is {pct(R['dissimilar_subsets']['0.9']['accuracy'])}.
- Limit: the source publishes no part, batch or session ID, so two different shots of one physical part cannot be ruled out across splits.

## 4. Preprocessing, augmentation and training
- Input: grey repeated to 3 channels, per-channel mean subtraction, scale 0.017.
- Augmentation ({H['views'] - 1} extra views per training photo): horizontal flip, rotation 0-360 degrees, scale 0.92-1.08, shift 4%, contrast 0.8-1.2, brightness +/-30, Gaussian blur, Gaussian noise.
- Stage 1: frozen backbone, L2 logistic head (class balanced).
- Stage 2: fine-tune the last inverted-residual block, the 1280-channel convolution and the head. Adam, cosine schedule, dropout 0.2, weight decay, class-weighted cross-entropy. BatchNorm is folded into the convolutions. Best epoch {H['best_epoch']} of {len(H['history'])}.
- Implementation: PyTorch was not available, so the frozen trunk runs in ONNX Runtime and the trainable tail has NumPy forward and backward passes, checked against numerical gradients.

![Fine-tuning history](figures/history.png)

## 5. Results
Operating threshold {m['threshold']:.2f}, chosen on validation by minimising 10 x missed defects + false alarms.

{table(['Metric', 'Test', '95% Wilson interval'], [['Accuracy', pct(m['accuracy']), ci('accuracy_ci95')], ['Recall', pct(m['recall']), ci('recall_ci95')], ['Specificity', pct(m['specificity']), ci('specificity_ci95')], ['Precision', pct(m['precision']), ''], ['F1', pct(m['f1']), ''], ['ROC AUC', f"{m['roc_auc']:.4f}", '']])}

Validation: accuracy {pct(R['val']['accuracy'])}, recall {pct(R['val']['recall'])}, {R['val']['fp']} false alarms, {R['val']['fn']} missed.

{table(['Model (threshold from validation)', 'Accuracy', 'ROC AUC', 'False alarms', 'Missed'], [[k, pct(v['accuracy']), f"{v['roc_auc']:.3f}", v['fp'], v['fn']] for k, v in models.items()])}

Fine-tuning and the frozen backbone differ by only a couple of test photos, too few to be statistically meaningful.

Review band: scores from {rb['band'][0]} to {rb['band'][1]} go to a human ({rb['sent_to_human']} of {m['n']} test photos).

![Test curves](figures/test_curves.png)

## 6. Misclassification analysis
The deployed model made no errors on clean test photos, and none on validation at this threshold, so errors are studied on the frozen-backbone model and under simulated factory conditions ({len(R['error_cases'])} example cases are browsable in the app's Error lab).

![Errors](figures/errors.png)

{table(['Stress on test photos', 'Accuracy', 'Recall', 'False alarms', 'Missed'], [[k, pct(v['accuracy']), pct(v['recall']), v['fp'], v['fn']] for k, v in R['robustness'].items()])}

![Robustness](figures/robustness.png)

Findings:
- **Missed defects** (the costly error) come from low contrast, blur and noise, which erase small nicks and pinholes.
- **False alarms** rise sharply when good parts are dimmed. Dim photos resemble the darker backdrop common among defective parts.
- **Class activation maps** are 7x7 and sometimes light up on background. They are a hint, not a defect locator.

## 7. Background shortcut
Using only the four image corners, which contain no part, a linear model reaches ROC AUC {corner:.3f}. Median corner grey in training: good {R['train_median_background_by_class']['ok']:.0f}, defective {R['train_median_background_by_class']['defective']:.0f}. Replacing the background with flat grey lowers test accuracy to {pct(R['robustness']['background flattened']['accuracy'])}. So the network mostly reads the part, but not only the part. Both slices (darker and lighter background) score {pct(R['slices']['darker background']['accuracy'])} and {pct(R['slices']['lighter background']['accuracy'])}, but the darker slice has only {R['slices']['darker background']['n'] - R['slices']['darker background']['defective']} good parts.

## 8. Deployment
**Serving.** ONNX model (`models/casting_qc.onnx`), REST API (`api/server.py`), CLI (`python -m qc.infer`) and an in-browser demo. Median latency {R['latency_ms']['median']:.0f} ms (p95 {R['latency_ms']['p95']:.0f} ms) per 224x224 image on a 2-core server CPU, excluding image capture and decoding.

**Guard.** Images unlike any training photo are sent to review. It rejected noise, a gradient, a checkerboard and a cat photo, and flagged {R['guard']['test_parts_wrongly_flagged']} test parts. It does not detect subtle drift or a new kind of defect.

**Limitations**
- One product, one top view, one camera and lighting setup.
- Binary output; no defect type, size or location. 224x224 input can lose tiny defects.
- Sensitive to exposure, focus and noise (section 6); background shortcut (section 7).
- Test set is small: true recall could be as low as {pct(m['recall_ci95'][0])} even with no observed miss.
- The API has no authentication or TLS; put it behind a gateway.
- Dataset licence is non-commercial. A commercial system needs its own data.

**Before production**
1. Fix a neutral backdrop and controlled lighting; calibrate exposure daily.
2. Collect new images from the real line, including every defect type, with part IDs; split by part and date.
3. Run in shadow mode next to inspectors; agree a minimum recall and measure it on several hundred new defects.
4. Keep a manual route for review cases and for camera or model failure.
5. Log images and scores; monitor reject rate and brightness; re-validate after any change to product, tool or camera; version models for rollback.
"""

def to_html(md):
    def inline(s):
        s = html.escape(s, quote=False)
        s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
        return re.sub(r"`(.+?)`", r"<code>\1</code>", s)
    out, block = [], None
    def close():
        nonlocal block
        if block: out.append(f"</{block}>"); block = None
    for line in md.splitlines():
        img = re.match(r"!\[(.*)\]\((.*)\)", line)
        item = re.match(r"(-|\d\.) (.*)", line)
        if img:
            close(); data = base64.b64encode((C.REPORTS / img[2]).read_bytes()).decode()
            out.append(f'<img alt="{img[1]}" src="data:image/png;base64,{data}">')
        elif line.startswith("#"):
            close(); n = len(line) - len(line.lstrip("#")); out.append(f"<h{n}>{inline(line[n:].strip())}</h{n}>")
        elif line.startswith("|"):
            if set(line) <= {"|", "-"}: continue
            tag = "td"
            if block != "table": close(); out.append("<table>"); block, tag = "table", "th"
            out.append("<tr>" + "".join(f"<{tag}>{inline(c.strip())}</{tag}>" for c in line.strip("|").split("|")) + "</tr>")
        elif item:
            want = "ul" if item[1] == "-" else "ol"
            if block != want: close(); out.append(f"<{want}>"); block = want
            out.append(f"<li>{inline(item[2])}</li>")
        else:
            close()
            if line: out.append(f"<p>{inline(line)}</p>")
    close()
    css = "body{font:11pt/1.45 'DejaVu Sans',sans-serif;color:#17202a}h1{font-size:19pt}h2{font-size:14pt;margin-top:18px;break-after:avoid}table{border-collapse:collapse;width:100%;font-size:9.5pt;break-inside:avoid}td,th{border:1px solid #bbb;padding:3px 7px;text-align:left}img{max-width:100%;break-inside:avoid}"
    return f"<!DOCTYPE html><meta charset='utf-8'><style>{css}</style>" + "\n".join(out)

def main():
    md = build()
    (C.REPORTS / "MODEL_REPORT.md").write_text(md)
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(); pg = b.new_page(); pg.set_content(to_html(md))
        pg.pdf(path=str(C.REPORTS / "MODEL_REPORT.pdf"), format="A4", margin={k: "16mm" for k in ("top", "bottom", "left", "right")}, print_background=True)
        b.close()

if __name__ == "__main__":
    main()
