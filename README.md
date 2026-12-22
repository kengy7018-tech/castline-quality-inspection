# CastLine: casting quality inspection with transfer learning

Classifies top-view photos of cast pump impellers as **acceptable** or **defective**. MobileNetV2 (ImageNet) with a fine-tuned last block, trained on CPU. Full results and limits: [`reports/MODEL_REPORT.md`](reports/MODEL_REPORT.md).

## Quick start (uses the shipped model)
```bash
pip install -r requirements.txt
python -m http.server 8000 -d app          # interactive demo: http://localhost:8000
python api/server.py --port 8001           # REST API
curl --data-binary @part.jpg http://127.0.0.1:8001/predict
python -m qc.infer part.jpg --cam heat.png # command line
```

## Reproduce training
```bash
python -m qc.get_data     # dataset (CC BY-NC-ND 4.0) and pretrained weights
python -m qc.train        # audit, split, augment, train (about 15 min on 2 CPU cores)
python -m qc.evaluate     # metrics, errors, robustness, figures
python -m qc.export_web   # data for the web demo
python -m qc.report       # MODEL_REPORT.md / .pdf (needs `playwright install chromium`)
python -m unittest discover -s tests   # parity test also needs Node.js
```

## Layout
| Path | What it is |
|---|---|
| `qc/data.py` | near-duplicate grouping and group-aware split |
| `qc/augment.py` | training-only augmentation |
| `qc/caffe.py`, `qc/onnxio.py` | pretrained weight reader, ONNX writer |
| `qc/tail.py`, `qc/train.py` | fine-tuning with NumPy backpropagation |
| `qc/evaluate.py` | test metrics, shortcut probes, error analysis |
| `qc/infer.py`, `api/server.py` | inference and REST API |
| `app/` | web demo; `engine.js` runs the network in the browser |
| `tests/` | split, metrics, API and browser-parity tests |

## API
`GET /health`, `POST /predict` with raw image bytes (max 8 MB). Response: `decision` (ACCEPTABLE, DEFECTIVE or REVIEW), `probability_defective`, `threshold`, `reasons`, `latency_ms`. No authentication: keep it on a private network.

## Credits and licences
- Photos: Ravirajsinh Dabhi, *Casting product image data for quality inspection* (Kaggle), CC BY-NC-ND 4.0. Non-commercial use only. `app/data/atlas.png` holds resized copies for the demo.
- Mirror used to fetch them: github.com/peotrannnn/Casting-Quality-Inspection-using-ML-DL (only its raw images are used).
- MobileNetV2 weights: github.com/shicai/MobileNet-Caffe, BSD-3-Clause.
