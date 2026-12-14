"""Validate B0 and B1 track files against the same cached detections."""
import json

import numpy as np

from run_b1 import Boxes, ROOT, ReIDTracker


def check(method):
    root = ROOT / "runs" / method.lower() / "test/all"
    cfg = json.loads((root / "config.json").read_text())
    for name, length in json.loads((root / "lengths.json").read_text()).items():
        tracker = ReIDTracker(cfg["tracker"], cfg.get("weight", 0), cfg.get("alpha", .1))
        if method == "B1":
            with np.load(root / "embeddings" / (name + ".npz")) as data:
                vectors, offsets = data["vectors"], data["offsets"]
            if not np.isfinite(vectors).all() or len(offsets) != length + 1:
                raise ValueError(name)
        cache = ROOT / "runs/b0/test/all/detections" / (name + ".jsonl")
        expected = (root / "trackers" / method / "data" / (name + ".txt")).read_text().splitlines()
        actual = []
        for i, line in enumerate(cache.read_text().splitlines(), 1):
            boxes = Boxes(np.asarray(json.loads(line)["xyxy_conf_cls"], np.float32).reshape(-1, 6), (1, 1))
            tracker.features = (vectors[offsets[i-1]:offsets[i]] if method == "B1"
                                else np.zeros((len(boxes), 2)))
            if len(boxes) != len(tracker.features):
                raise ValueError((name, i))
            for x, y, r, b, tid, score, *_ in tracker.update(boxes, None):
                actual.append(f"{i},{int(tid)},{x:.4f},{y:.4f},{r-x:.4f},{b-y:.4f},{score:.6f},-1,-1,-1")
        if actual != expected or i != length:
            raise ValueError(f"{method} replay mismatch on {name}")
        print(method, name, len(actual), "rows matched", flush=True)


if __name__ == "__main__":
    check("B0")
    check("B1")
