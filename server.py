"""Inference REST API on the standard library.  python api/server.py --port 8000
GET /health   POST /predict (body = raw image bytes)"""
import argparse, json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qc.infer import Inspector

MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 25_000_000
inspector = None

class Handler(BaseHTTPRequestHandler):
    def send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            return self.send(200, {"status": "ok", "threshold": inspector.meta["threshold"]})
        self.send(404, {"error": "use GET /health or POST /predict"})

    def do_POST(self):
        if self.path != "/predict":
            return self.send(404, {"error": "unknown path"})
        try:
            n = int(self.headers.get("Content-Length", 0))
        except ValueError:
            n = 0
        if not 0 < n <= MAX_BYTES:
            return self.send(413 if n > MAX_BYTES else 400, {"error": "send 1 byte to 8 MB of image data"})
        img = cv2.imdecode(np.frombuffer(self.rfile.read(n), np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is None or img.size > MAX_PIXELS:
            return self.send(400, {"error": "body is not a supported image"})
        result = inspector.inspect(img)
        result.pop("cam")
        self.send(200, result)

def serve(host="127.0.0.1", port=8000):
    global inspector
    inspector = Inspector()
    return ThreadingHTTPServer((host, port), Handler)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    print(f"listening on http://{a.host}:{a.port}")
    serve(a.host, a.port).serve_forever()
