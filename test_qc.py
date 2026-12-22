"""python -m unittest discover -s tests"""
import json, subprocess, sys, threading, unittest, urllib.request
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "api")]
from qc import config as C, data, metrics

HAVE_DATA = (C.WORK / "data.npz").exists()

class Split(unittest.TestCase):
    def test_groups_never_cross_splits(self):
        rng = np.random.default_rng(0)
        groups, labels = np.repeat(np.arange(60), 3), np.repeat(rng.integers(0, 2, 60), 3)
        split = data.split_groups(groups, labels)
        for g in range(60):
            self.assertEqual(len(set(split[groups == g])), 1)

    @unittest.skipUnless(HAVE_DATA, "run qc.train first")
    def test_real_split_is_leak_free(self):
        d = np.load(C.WORK / "data.npz")
        s, g = d["split"], d["groups"]
        for gid in np.unique(g):
            self.assertEqual(len(set(s[g == gid])), 1)
        sim = data.thumbs(list(d["images"][s == "test"])) @ data.thumbs(list(d["images"][s != "test"])).T
        self.assertLess(float(sim.max()), 0.99)

class Metrics(unittest.TestCase):
    def test_counts(self):
        m = metrics.at_threshold([1, 1, 0, 0], [.9, .1, .8, .2], .5)
        self.assertEqual((m["tp"], m["fn"], m["fp"], m["tn"]), (1, 1, 1, 1))

@unittest.skipUnless(HAVE_DATA, "needs trained model and data")
class Serving(unittest.TestCase):
    def test_api(self):
        import server
        srv = server.serve(port=0)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_port}/predict"
        d = np.load(C.WORK / "data.npz")
        for label, expect in ((0, "ACCEPTABLE"), (1, "DEFECTIVE")):
            i = np.nonzero((d["split"] == "test") & (d["labels"] == label))[0][0]
            body = cv2.imencode(".png", d["images"][i])[1].tobytes()
            res = json.load(urllib.request.urlopen(urllib.request.Request(url, body), timeout=30))
            self.assertEqual(res["decision"], expect)
        with self.assertRaises(urllib.error.HTTPError):
            urllib.request.urlopen(urllib.request.Request(url, b"not an image"), timeout=30)
        srv.shutdown(); srv.server_close()

    def test_browser_engine_matches_onnx(self):
        d, o = np.load(C.WORK / "data.npz"), np.load(C.WORK / "test_outputs.npz")
        pick = np.linspace(0, len(o["index"]) - 1, 12).astype(int)
        raw = d["images"][o["index"][pick]].tobytes()
        out = json.loads(subprocess.run(["node", str(ROOT / "tests/parity.js")], input=raw, capture_output=True, check=True).stdout)
        self.assertLess(float(np.abs(np.array(out["probs"]) - o["probs"][pick]).max()), 0.01)

if __name__ == "__main__":
    unittest.main()
