"""Constrain only newly eligible low-score second-stage matches."""
import csv
import json

import numpy as np
from ultralytics.trackers.basetrack import TrackState
from ultralytics.trackers.utils import matching

from eval_low_score import BASE, LEVELS, OUT as PREVIOUS, run
from eval_tile_fusion import settings
from eval_tiles import ROOT, WEIGHTS, WEIGHT_SHA, cv2, digest, torch
from exp_d_cmc import CMCConditionalTracker
from optimize import write


OUT = ROOT / "results/low_score_position"
GATE = 5.9915
LOW = min(LEVELS)
METRICS = ("HOTA", "DetA", "CLR_FP", "heavy_gt", "heavy_matched")


def restrict_costs(costs, tracks, detections, kalman, max_position_distance=GATE):
    extra = np.array([d.score <= BASE for d in detections])
    for i, track in enumerate(tracks):
        candidates = np.flatnonzero(extra & (costs[i] <= .5))
        if len(candidates):
            measurements = np.stack([detections[j].xywh for j in candidates])
            squared = kalman.gating_distance(track.mean, track.covariance, measurements, only_position=True)
            costs[i, candidates[squared > max_position_distance]] = 1.


class PositionGatedP3(CMCConditionalTracker):
    max_position_distance = GATE

    def restrict_extra(self, costs, tracks, detections):
        restrict_costs(costs, tracks, detections, self.kalman_filter, self.max_position_distance)

    def _second_association(self, pool, remaining, detections, activated, refound, lost):
        tracks = [pool[i] for i in remaining if pool[i].state == TrackState.Tracked]
        if not tracks or not detections:
            return super()._second_association(pool, remaining, detections, activated, refound, lost)
        costs = matching.iou_distance(tracks, detections)
        self.restrict_extra(costs, tracks, detections)
        matches, unmatched, _ = matching.linear_assignment(costs, thresh=.5)
        self._apply_matches(matches, tracks, detections, activated, refound)
        for i in unmatched:
            tracks[i].mark_lost()
            lost.append(tracks[i])


def combined(rows, floor, gate=False):
    return next(row for row in rows if row["sequence"] == "COMBINED_SEQ"
                and row["effective_low"] == floor and row["position_gate"] == gate)


def main():
    if digest(WEIGHTS) != WEIGHT_SHA:
        raise ValueError("Wrong YOLO11m checkpoint")
    torch.set_num_threads(1)
    cv2.setNumThreads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    lock = json.loads((ROOT / "results/tile_fusion/locked.json").read_text())
    cfg, assoc, fast, downscale, shared = settings(lock, lock["detector"])
    protocol = json.loads((PREVIOUS / "locked.json").read_text())
    protocol.pop("baseline")
    protocol.pop("selected")
    if any(protocol[k] != v for k, v in shared.items()):
        raise ValueError("Locked P3 or shared detector settings changed")
    arms = ((BASE, BASE), (LOW, LOW))
    tune = run("tune", arms, cfg, assoc, fast, downscale, protocol, position_tracker=PositionGatedP3)
    write(OUT / "tune.csv", tune)
    base, direct, gated = combined(tune, BASE), combined(tune, LOW), combined(tune, LOW, True)
    with (PREVIOUS / "tune.csv").open(newline="") as stream:
        previous = {(float(r["detector_conf"]), float(r["track_low_thresh"])): r for r in csv.DictReader(stream)
                    if r["sequence"] == "COMBINED_SEQ"}
    for row, pair in ((base, arms[0]), (direct, arms[1])):
        if any(float(row[k]) != float(previous[pair][k]) for k in METRICS):
            raise ValueError(f"Control did not reproduce the archived tune result: {pair}")
    qualifies = (gated["HOTA"] >= base["HOTA"] + .05 and gated["DetA"] >= base["DetA"]
                 and gated["heavy_matched"] > base["heavy_matched"] and gated["CLR_FP"] <= base["CLR_FP"] * 1.10)
    (OUT / "locked.json").write_text(json.dumps(dict(protocol=protocol, mahalanobis_squared_max=GATE,
                    baseline=base, direct=direct, gated=gated, passed=qualifies), indent=2) + "\n")
    if qualifies:
        rows = []
        for split in ("test", "mot20"):
            rows.extend(run(split, arms, cfg, assoc, fast, downscale, protocol, position_tracker=PositionGatedP3))
            write(OUT / "heldout.csv", rows)


if __name__ == "__main__":
    main()
