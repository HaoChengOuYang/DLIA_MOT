"""Replay v2 tracker rows over a v2 cache and score them with TrackEval.

  python replay_v2.py parity   # v2 core reproduces the locked association study byte for byte
"""
import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from ultralytics.engine.results import Boxes

from cache_v2 import MOT17, MOT20, load_split
from eval_b0 import evaluate
from run_b0 import prepare_gt
from tracker_v2 import TrackerConfig, make_tracker

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "runs/v2/cache"


def mot_line(frame, x, y, r, b, tid, score):
    return f"{frame},{int(tid)},{x:.4f},{y:.4f},{r-x:.4f},{b-y:.4f},{score:.6f},-1,-1,-1\n"


def run(cache_dir, row, cfg, out, split, cmc_dir=None, force_fps=None):
    """Write out/trackers/{row}/data/{seq}.txt, out/gt and out/refind.csv; return TrackEval's combined row."""
    data = load_split(cache_dir)
    out = Path(out)
    tracks = out / "trackers" / row / "data"
    tracks.mkdir(parents=True, exist_ok=True)
    benchmark = "MOT20" if next(iter(data)).startswith("MOT20") else "MOT17"
    refinds = []
    for name, seq in data.items():
        source = (MOT20 if benchmark == "MOT20" else MOT17) / name / "gt/gt.txt"
        prepare_gt(source, out / "gt" / name / "gt/gt.txt", seq.first, seq.first + len(seq.boxes) - 1)
        tracker = make_tracker(replace(cfg, fps=force_fps or seq.fps))
        warps = None
        if cfg.cmc:
            with np.load(Path(cmc_dir or CACHE.parent / "cmc" / benchmark / split) / f"{name}.npz") as z:
                warps = z["H"]
            if len(warps) != len(seq.boxes):
                raise ValueError(f"CMC length mismatch: {name}")
        with (tracks / f"{name}.txt").open("w") as stream:
            for t, (boxes, feats) in enumerate(zip(seq.boxes, seq.feats), 1):
                tracker.features = feats
                if warps is not None:
                    tracker.warp = warps[t - 1]
                for x, y, r, b, tid, score, *_ in tracker.update(Boxes(boxes, (1, 1)), None):
                    stream.write(mot_line(t, x, y, r, b, tid, score))
        refinds += [(name, f, tid) for f, tid in getattr(tracker, "refind_log", [])]
    with (out / "refind.csv").open("w", newline="") as f:
        csv.writer(f).writerows([("sequence", "frame", "track_id"), *refinds])
    lengths = {name: len(seq.boxes) for name, seq in data.items()}
    combined = evaluate(out, lengths, row, benchmark)[-1]
    keys, values = (out / "evaluation" / row / "pedestrian_summary.txt").read_text().splitlines()
    extra = dict(zip(keys.split(), values.split()))
    return dict(row=row, **combined, DetA=float(extra["DetA"]), AssA=float(extra["AssA"]), refinds=len(refinds))


PARITY = {"B0": TrackerConfig(reid=False), "B1": TrackerConfig(),
          "P1": TrackerConfig(motion=True), "P2": TrackerConfig(protection=True),
          "P3": TrackerConfig(motion=True, protection=True)}


def parity():
    """With F1 forced to 30 fps and no veto/CMC/re-find, reproduce results/association/*/tracks exactly."""
    out = ROOT / "runs/v2/parity"
    bad = []
    for row, cfg in PARITY.items():
        run(CACHE / "old640/test", row, cfg, out / row, "test", force_fps=30)
        for ref in sorted((ROOT / "results/association" / row / "tracks").glob("*.txt")):
            mine = out / row / "trackers" / row / "data" / ref.name
            if mine.read_text() != ref.read_text():
                bad.append(f"{row}/{ref.name}")
    if bad:
        raise SystemExit(f"PARITY FAILED {bad}")
    print("PARITY OK", *PARITY)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["parity"])
    args = parser.parse_args()
    if args.command == "parity":
        parity()


if __name__ == "__main__":
    main()
