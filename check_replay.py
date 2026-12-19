"""Validate track files against the same cached detections."""
import json

import numpy as np

from run_b1 import Boxes, ROOT, ReIDTracker
from run_p1 import MotionTracker
from run_p2 import ProtectedTracker
from run_p3 import CombinedTracker


def check(method, split="test/all", disable_motion=False, disable_protection=False, combined=False):
    root = ROOT / "runs" / method.lower() / split
    cfg = json.loads((root / "config.json").read_text())
    for name, length in json.loads((root / "lengths.json").read_text()).items():
        tracker = ReIDTracker(cfg["tracker"], cfg.get("weight", 0), cfg.get("alpha", .1))
        if method == "P1" or disable_motion:
            tracker = MotionTracker(cfg, enabled=not disable_motion)
        if method == "P2" or disable_protection:
            tracker = ProtectedTracker(cfg, enabled=not disable_protection)
        if method == "P3" or combined:
            tracker = CombinedTracker(cfg, motion=method in ("P1", "P3"), protection=method in ("P2", "P3"))
        if method != "B0":
            with np.load(ROOT / "runs/b1" / split / "embeddings" / (name + ".npz")) as data:
                vectors, offsets = data["vectors"], data["offsets"]
            if not np.isfinite(vectors).all() or len(offsets) != length + 1:
                raise ValueError(name)
        cache = ROOT / "runs/b0" / split / "detections" / (name + ".jsonl")
        expected = (root / "trackers" / method / "data" / (name + ".txt")).read_text().splitlines()
        actual = []
        for i, line in enumerate(cache.read_text().splitlines(), 1):
            boxes = Boxes(np.asarray(json.loads(line)["xyxy_conf_cls"], np.float32).reshape(-1, 6), (1, 1))
            tracker.features = (vectors[offsets[i-1]:offsets[i]] if method != "B0"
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
