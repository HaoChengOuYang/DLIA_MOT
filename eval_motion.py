"""Isolate one-step prediction using identical GT histories for both predictors."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from ultralytics.trackers.utils.kalman_filter import KalmanFilterXYAH
from motion import Motion


def errors(pred, truth):
    size = np.array([pred[2]*pred[3], pred[3]])
    gt_size = np.array([truth[2]*truth[3], truth[3]])
    delta = truth[:2]-pred[:2]
    overlap = np.minimum(size/2, delta+gt_size/2) - np.maximum(-size/2, delta-gt_size/2)
    intersection = np.maximum(overlap, 0).prod()
    iou = intersection / (size.prod()+gt_size.prod()-intersection)
    return [np.linalg.norm(delta), np.linalg.norm(delta)/truth[3], iou]


def evaluate(gt_dir, target):
    groups = defaultdict(list)
    kf = KalmanFilterXYAH()
    files = sorted(gt_dir.glob("*/gt/gt.txt"))
    if len(files) != 7:
        raise ValueError("Expected seven complete test sequences")
    for path in files:
        tracks = {}
        for row in sorted(np.loadtxt(path, delimiter=","), key=lambda r: r[0]):
            frame, tid, x, y, w, h, flag, label = row[:8]
            if flag != 1 or label != 1 or min(w, h) <= 0:
                continue
            truth = np.array([x+w/2, y+h/2, w/h, h])
            if tid not in tracks or tracks[tid][0].frame != frame-1:
                hist = Motion()
                mean, cov = kf.initiate(truth)
            else:
                hist, mean, cov = tracks[tid]
                mean, cov = kf.predict(mean, cov)
                if hist.state != "warmup":
                    corrected = mean.copy()
                    corrected[:2] += hist.offset(frame, mean[4:6])
                    result = errors(mean, truth) + errors(corrected, truth)
                    groups[hist.state].append(result)
                    groups["all"].append(result)
                mean, cov = kf.update(mean, cov, truth)
            hist.observe(frame, truth[:2], h)
            tracks[tid] = hist, mean, cov
    with target.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["estimated_state", "n", "KF_px", "KF_normalized", "KF_IoU",
                         "P1_px", "P1_normalized", "P1_IoU"])
        for name, rows in sorted(groups.items()):
            writer.writerow([name, len(rows), *np.mean(rows, axis=0).round(7)])


if __name__ == "__main__":
    target = Path("results/p1")
    target.mkdir(exist_ok=True, parents=True)
    evaluate(Path("runs/b1/test/all/gt"), target / "motion.csv")
