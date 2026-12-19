"""Replay shared chunks through five locked methods, resetting only at sequence boundaries."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from cache20 import CACHE, LENGTHS
from optimize import METHODS, ReIDTracker, MotionTracker, ProtectedTracker, CombinedTracker, Boxes
from run_b0 import BYTETracker, IterableSimpleNamespace
from run_b1 import digest

ROOT = Path("runs/mot20")
OUT = Path("results/mot20")


def tracker_for(method):
    cfg = json.loads(Path("results/association/test_inputs.json").read_text())
    lock = json.loads(Path("results/association/locked.json").read_text())
    cfg["weight"] = lock["weight"]
    if method == "B0":
        return BYTETracker(IterableSimpleNamespace(**cfg["tracker"]))
    if method == "B1":
        tracker = ReIDTracker(cfg["tracker"], cfg["weight"], cfg["alpha"])
    else:
        tracker = {"P1":MotionTracker,"P2":ProtectedTracker,"P3":CombinedTracker}[method](cfg)
    tracker.policy_name = lock["policy"]
    return tracker


def replay(method, wait):
    target = ROOT/"trackers"/method/"data"
    target.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name,n in LENGTHS.items():
        tracker = tracker_for(method)
        dest = target/(name+".txt")
        tmp = dest.with_suffix(".partial")
        with tmp.open("w") as f:
            for start in range(1,n+1,100):
                path = CACHE/f"{name}_{start:06}.npz"
                while wait and not path.exists():
                    time.sleep(3)
                manifest[path.name] = digest(path)
                with np.load(path) as z:
                    det, features, offsets = z["boxes"],z["vectors"],z["offsets"]
                if (len(offsets)!=min(n-start+1,100)+1 or offsets[-1]!=len(det)
                        or len(features)!=len(det) or not np.isfinite(features).all()):
                    raise ValueError(path)
                for j,(lo,hi) in enumerate(zip(offsets,offsets[1:])):
                    boxes = Boxes(det[lo:hi],(1,1))
                    tracker.features = features[lo:hi]
                    for x,y,r,b,tid,score,*_ in tracker.update(boxes,None):
                        f.write(f"{start+j},{int(tid)},{x:.4f},{y:.4f},{r-x:.4f},{b-y:.4f},{score:.6f},-1,-1,-1\n")
                f.flush()
                print(method,name,tracker.frame_id,flush=True)
        if tracker.frame_id != n:
            raise ValueError(name)
        tmp.replace(dest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=5) as pool:
        jobs = [pool.submit(replay, m, args.wait) for m in METHODS]
        hashes = [job.result() for job in jobs]
    if not all(h == hashes[0] for h in hashes):
        raise ValueError("Cache mismatch")
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT/"cache_sha256.json").write_text(json.dumps(hashes[0],indent=2))
