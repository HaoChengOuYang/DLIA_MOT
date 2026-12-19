"""Add a read-only OSNet gate to position-gated low-score matches."""
import json

import numpy as np

from eval_low_score import BASE, run
from eval_low_score_position import GATE, LOW, METRICS, OUT as PREVIOUS, PositionGatedP3
from eval_tile_fusion import settings
from eval_tiles import ROOT, WEIGHTS, WEIGHT_SHA, cv2, digest, torch
from optimize import write


OUT = ROOT / "results/low_score_appearance"
MIN_COSINE = .80


class AppearanceGatedP3(PositionGatedP3):
    min_cosine = MIN_COSINE

    def __init__(self, *args, min_cosine=MIN_COSINE, max_position_distance=GATE, **kwargs):
        super().__init__(*args, **kwargs)
        self.min_cosine = min_cosine
        self.max_position_distance = max_position_distance

    def restrict_extra(self, costs, tracks, detections):
        super().restrict_extra(costs, tracks, detections)
        extra = np.array([d.score <= BASE for d in detections])
        for i, track in enumerate(tracks):
            pairs = np.flatnonzero(extra & (costs[i] <= .5))
            if not len(pairs):
                continue
            old = self.memory.get(track.track_id)
            if old is None:
                costs[i, pairs] = 1.
                continue
            observed = self.features[[detections[j].idx for j in pairs]]
            costs[i, pairs[observed @ old < self.min_cosine]] = 1.


def main():
    if digest(WEIGHTS) != WEIGHT_SHA:
        raise ValueError("Wrong YOLO11m checkpoint")
    torch.set_num_threads(1)
    cv2.setNumThreads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    lock = json.loads((ROOT / "results/tile_fusion/locked.json").read_text())
    cfg, assoc, fast, downscale, shared = settings(lock, lock["detector"])
    previous = json.loads((PREVIOUS / "locked.json").read_text())
    protocol = previous["protocol"]
    if any(protocol[k] != v for k, v in shared.items()) or previous["mahalanobis_squared_max"] != GATE:
        raise ValueError("Locked P3, detector or position gate changed")

    def evaluate_split(split):
        return run(split, ((BASE, BASE),), cfg, assoc, fast, downscale, protocol,
                   position_tracker=PositionGatedP3, appearance_tracker=AppearanceGatedP3)

    tune = evaluate_split("tune")
    write(OUT / "tune.csv", tune)
    base, position, appearance = [row for row in tune if row["sequence"] == "COMBINED_SEQ"]
    for row, prior in ((base, previous["baseline"]), (position, previous["gated"])):
        if any(row[k] != prior[k] for k in METRICS):
            raise ValueError("A control did not reproduce the archived tune result")
    passes = (appearance["HOTA"] >= base["HOTA"] + .05 and appearance["DetA"] >= base["DetA"]
              and appearance["heavy_matched"] > base["heavy_matched"]
              and appearance["CLR_FP"] <= base["CLR_FP"] * 1.10)
    (OUT / "locked.json").write_text(json.dumps(dict(protocol=protocol, mahalanobis_squared_max=GATE,
                        cosine_min=MIN_COSINE, baseline=base, position=position, appearance=appearance,
                        passed=passes), indent=2) + "\n")
    if passes:
        heldout = []
        for split in ("test", "mot20"):
            heldout.extend(evaluate_split(split))
            write(OUT / "heldout.csv", heldout)


if __name__ == "__main__":
    main()
