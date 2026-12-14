"""Tune on seven validation slices, then replay the frozen choice on all five trackers."""
import argparse
import csv
import json
import shutil
from collections import Counter
from decimal import Decimal
from pathlib import Path

import numpy as np
from run_b1 import Boxes, ReIDTracker, digest
from run_p1 import MotionTracker
from run_p2 import ProtectedTracker
from run_p3 import CombinedTracker
from run_b0 import BYTETracker, IterableSimpleNamespace, evaluate

OUT = Path("results/association")
METHODS = ["B0", "B1", "P1", "P2", "P3"]
GRID = [("original", .25), ("original", .05), ("original", .10),
        ("gated", .1), ("gated", .25), ("gated", .5),
        ("centered", .15), ("centered", .4), ("penalty", .25), ("penalty", .6)]


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def inputs(split):
    base, reid = [Path("runs") / m / split / "all" for m in ("b0", "b1")]
    cfg = json.loads((reid / "config.json").read_text())
    lengths = json.loads((base / "lengths.json").read_text())
    if len(lengths) != 7 or sum(lengths.values()) != (532 if split == "tune" else 2659):
        raise ValueError(lengths)
    cfg["embeddings_sha256"] = {}
    data = {}
    for name, n in lengths.items():
        cache = base / "detections" / (name+".jsonl")
        features = reid / "embeddings" / (name+".npz")
        if digest(cache) != cfg["detections_sha256"][name]:
            raise ValueError(cache)
        cfg["embeddings_sha256"][name] = digest(features)
        with np.load(features) as z:
            vectors, offsets = z["vectors"], z["offsets"]
        records = [json.loads(line) for line in cache.read_text().splitlines()]
        if len(records) != n or len(offsets) != n+1 or offsets[-1] != len(vectors):
            raise ValueError(name)
        frames = []
        for i, record in enumerate(records):
            boxes = Boxes(np.asarray(record["xyxy_conf_cls"], np.float32).reshape(-1, 6), (1, 1))
            feats = vectors[offsets[i]:offsets[i+1]]
            if len(boxes) != len(feats) or record["frame"] != records[0]["frame"]+i:
                raise ValueError((name, i))
            frames.append((boxes, feats))
        data[name] = frames
    if split == "test":
        ref = json.loads(Path("results/p3/config.json").read_text())
        for key in ("tracker", "embeddings_sha256", "detections_sha256", "alpha", "osnet_sha256"):
            if ref[key] != cfg[key]:
                raise ValueError(key)
    (OUT / (split+"_inputs.json")).write_text(json.dumps(cfg, indent=2))
    return base, cfg, lengths, data


def replay(dataset, method, policy, weight, folder):
    base, cfg, lengths, data = dataset
    tracks = folder / "trackers" / method / "data"
    tracks.mkdir(parents=True, exist_ok=True)
    shutil.copytree(base / "gt", folder / "gt", dirs_exist_ok=True)
    audit = Counter(assigned=0, above_spatial_threshold=0)
    for name, frames in data.items():
        if method == "B0":
            tracker = BYTETracker(IterableSimpleNamespace(**cfg["tracker"]))
        else:
            cls = {"P1": MotionTracker, "P2": ProtectedTracker, "P3": CombinedTracker}
            tracker = (ReIDTracker(cfg["tracker"], weight, cfg["alpha"]) if method == "B1"
                       else cls[method](dict(cfg, weight=weight)))
            tracker.policy_name = policy
            tracker.audit = audit
        path = tracks / (name+".txt")
        with path.open("w") as stream:
            for t, (boxes, feats) in enumerate(frames, 1):
                tracker.features = feats
                for x, y, r, b, tid, score, *_ in tracker.update(boxes, None):
                    stream.write(f"{t},{int(tid)},{x:.4f},{y:.4f},{r-x:.4f},{b-y:.4f},{score:.6f},-1,-1,-1\n")
        if method == "B0" or (policy, weight) == GRID[0]:
            old = base.parents[2] / method.lower() / base.parent.name / "all/trackers" / method / "data" / path.name
            if old.read_text() != path.read_text():
                raise ValueError(f"Baseline mismatch {old}")
    rows = evaluate(folder, lengths, method)
    summary = folder / "evaluation" / method / "pedestrian_summary.txt"
    keys, vals = summary.read_text().splitlines()
    extra = dict(zip(keys.split(), vals.split()))
    return dict(method=method, policy=policy, weight=weight, **rows[-1],
                **{k:extra[k] for k in ("DetA","AssA","IDTP","IDFP","IDFN")}, **audit)


def tune():
    dataset = inputs("tune")
    rows = []
    for policy, weight in GRID:
        print(policy, weight, flush=True)
        rows.append(replay(dataset, "B1", policy, weight, Path(f"runs/search/{policy}_{weight}")))
        write(OUT / "tune.csv", rows)
    winner = max(rows, key=lambda r:(r["HOTA"], r["IDF1"], -r["IDSW"]))
    print("LOCK", winner)
    (OUT / "locked.json").write_text(json.dumps(winner, indent=2))


def test():
    winner = json.loads((OUT / "locked.json").read_text())
    dataset = inputs("test")
    rows, changes = [], []
    for method in METHODS:
        folder = OUT / method
        policy, weight = ("none", 0) if method == "B0" else (winner["policy"], winner["weight"])
        tmp = Path("runs/optimized") / method
        if method == "B1":
            original = replay(dataset, method, *GRID[0], Path("runs/search/original_test"))
            write(OUT / "original_audit.csv", [original])
        rows.append(replay(dataset, method, policy, weight, tmp))
        folder.mkdir(exist_ok=True)
        shutil.copytree(tmp/"trackers"/method/"data", folder/"tracks", dirs_exist_ok=True)
        shutil.copytree(tmp/"evaluation"/method, folder/"trackeval", dirs_exist_ok=True)
        shutil.copyfile(tmp/"metrics.csv", folder/"metrics.csv")
        old = Path("runs") / method.lower() / "test/all/metrics.csv"
        with old.open() as a, (folder/"metrics.csv").open() as b:
            for x, y in zip(csv.DictReader(a), csv.DictReader(b), strict=True):
                if x["sequence"] != y["sequence"]:
                    raise ValueError(method)
                for k in ("HOTA","IDF1","MOTA","IDSW","CLR_FP","CLR_FN","Frag"):
                    changes.append(dict(method=method, sequence=x["sequence"], metric=k,
                                        before=x[k], after=y[k], delta=Decimal(y[k])-Decimal(x[k])))
        write(OUT / "test.csv", rows)
        write(OUT / "changes.csv", changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["tune","test"])
    OUT.mkdir(exist_ok=True, parents=True)
    {"tune":tune, "test":test}[parser.parse_args().phase]()
