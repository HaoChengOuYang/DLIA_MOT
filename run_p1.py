"""Replay the exact B1 inputs, correcting predicted boxes for first-stage matching."""
import argparse
import copy
import json
import shutil
from collections import Counter

import numpy as np

from motion import Motion
from run_b0 import ROOT, run_sequence, evaluate
from run_b1 import ReIDTracker, Replay, digest


class MotionTracker(ReIDTracker):
    def __init__(self, cfg, enabled=True):
        super().__init__(cfg["tracker"], cfg["weight"], cfg["alpha"])
        self.history = {}
        self.counts = Counter()
        self.enabled = enabled

    def first_costs(self, strack_pool, detections):
        self.states = {}
        predicted = []
        for track in strack_pool:
            tid = track.track_id
            hist = self.history.get(tid)
            if hist and hist.frame == self.frame_id-1:
                self.counts[hist.state] += 1
                if hist.state != "warmup":
                    self.states[tid] = hist.state
                if self.enabled and hist.state not in ("warmup", "move"):
                    # Keep the KF posterior and the second-stage matching identical to B1.
                    track = copy.copy(track)
                    track.mean = track.mean.copy()
                    track.mean[:2] += hist.offset(self.frame_id, track.mean[4:6])
            predicted.append(track)
        return super().first_costs(predicted, detections)

    def update(self, boxes, image):
        output = super().update(boxes, image)
        history = {}
        for track in self.tracked_stracks:
            if track.frame_id == self.frame_id:
                tid = track.track_id
                hist = self.history.get(tid) or Motion()
                x, y, _, h = boxes.xywh[track.idx]
                hist.observe(self.frame_id, (x, y), h)
                history[tid] = hist
        self.history = history
        return output


class CachedReplay(Replay):
    method = "P1"

    def __init__(self, path, tracker, length):
        with np.load(path) as cache:
            self.vectors, self.offsets = cache["vectors"], cache["offsets"]
        if (len(self.offsets) != length+1 or self.offsets[0] != 0 or self.offsets[-1] != len(self.vectors)
                or not np.isfinite(self.vectors).all()):
            raise ValueError(path)
        self.tracker = tracker

    def encoder(self, image, boxes, threshold):
        i = self.tracker.frame_id
        features = self.vectors[self.offsets[i]:self.offsets[i+1]]
        if len(features) != len(boxes):
            raise ValueError(f"Feature alignment at {i}")
        return features


def run_cached(method, tracker_cls, metadata, count_key):
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["tune", "test"], default="tune")
    args = parser.parse_args()
    suffix = "all" if args.split == "test" else "MOT17-02-FRCNN"
    b0, b1, out = [ROOT / "runs" / m / args.split / suffix for m in ("b0", "b1", method.lower())]
    for folder in (f"trackers/{method}/data", "videos", "detections"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    cfg = json.loads((b1 / "config.json").read_text())
    lengths = json.loads((b1 / "lengths.json").read_text())
    cfg.update(embeddings_sha256={}, **metadata)
    cfg[count_key] = {}
    for name, length in lengths.items():
        relative = f"detections/{name}.jsonl"
        shutil.copyfile(b0 / relative, out / relative)
        if digest(out / relative) != cfg["detections_sha256"][name] or digest(b1 / relative) != digest(out / relative):
            raise ValueError(f"Detection mismatch {name}")
        features = b1 / "embeddings" / (name + ".npz")
        cfg["embeddings_sha256"][name] = digest(features)
        replay = CachedReplay(features, tracker_cls(cfg), length)
        replay.method = method
        actual = run_sequence(ROOT / "data/raw/MOT17/train" / name, out, None, cfg["tracker"], args, replay)
        gt = f"gt/{name}/gt/gt.txt"
        if length != actual or digest(out / gt) != digest(b1 / gt) or digest(out / gt) != digest(b0 / gt):
            raise ValueError(f"GT mismatch {name}")
        cfg[count_key][name] = replay.tracker.counts
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    (out / "lengths.json").write_text(json.dumps(lengths, indent=2))
    evaluate(out, lengths, method)


if __name__ == "__main__":
    run_cached("P1", MotionTracker, {"motion_source_sha256": digest(ROOT / "motion.py")}, "motion_counts")
