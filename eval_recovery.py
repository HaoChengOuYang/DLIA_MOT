"""Descriptive visibility-event analysis, independent of TrackEval scoring."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from compare_p2 import METHODS, OUT


def events(vis):
    """Consecutive high-visibility anchors separated by a dip below 0.3."""
    last = None
    low = False
    for t in sorted(vis):
        if t-1 not in vis:
            last, low = None, False
        if vis[t] >= .7:
            if last is not None and low:
                yield last, t
            last, low = t, False
        elif vis[t] < .3:
            low = True


def match(gt, tracks):
    result = {}
    by_frame = defaultdict(list)
    for row in tracks:
        by_frame[int(row[0])].append(row)
    for t, rows in gt.items():
        if not by_frame[t]:
            continue
        a, b = np.array(rows), np.array(by_frame[t])
        x, y = a[:, None, 2:4], b[:, 2:4]
        w, h = a[:, None, 4:6], b[:, 4:6]
        inter = np.maximum(0, np.minimum(x+w, y+h)-np.maximum(x, y)).prod(axis=2)
        iou = inter/(w.prod(axis=2)+h.prod(axis=1)-inter)
        scores = np.where(iou >= .5, iou, 0.)
        for i, j in zip(*linear_sum_assignment(scores, maximize=True)):
            if scores[i, j] > 0:
                result[t, int(a[i, 1])] = int(b[j, 1])
    return result


def outcome(ids, tid, vis, before, after):
    def nearest(t, step):
        for offset in range(5):
            f = t + step*offset
            if vis.get(f, 0) < .7:
                break
            if (f, tid) in ids:
                return ids[f, tid]
    old, new = nearest(before, -1), nearest(after, 1)
    if old is None:
        return "missing_before"
    if new is None:
        return "missing_after"
    return "same" if old == new else "different"


def main(methods=METHODS, out=OUT, track_root=None):
    out.mkdir(exist_ok=True, parents=True)
    root = Path("runs/b0/test/all")
    rows = []
    totals = defaultdict(Counter)
    for seq in json.loads((root / "lengths.json").read_text()):
        gt, visibility = defaultdict(list), defaultdict(dict)
        for row in np.loadtxt(root / f"gt/{seq}/gt/gt.txt", delimiter=","):
            if row[6] == 1 and row[7] == 1:
                gt[int(row[0])].append(row)
                visibility[int(row[1])][int(row[0])] = row[8]
        matches = {}
        for m in methods:
            path = Path(f"runs/{m.lower()}/test/all/trackers/{m}/data/{seq}.txt")
            if track_root is not None:
                path = track_root / m / "tracks" / f"{seq}.txt"
            matches[m] = match(gt, np.loadtxt(path, delimiter=",", ndmin=2))
        for tid, vis in visibility.items():
            for before, after in events(vis):
                labels = [outcome(matches[m], tid, vis, before, after) for m in methods]
                rows.append([seq, tid, before, after, *labels])
                for m, label in zip(methods, labels):
                    totals[m][label] += 1
    with (out / "visibility_events.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sequence", "gt_id", "before_local", "after_local", *methods])
        writer.writerows(rows)
    with (out / "recovery.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        keys = ["same", "different", "missing_before", "missing_after"]
        writer.writerow(["method", "events", *keys, "same_pct_all"])
        for m in methods:
            counts = totals[m]
            rate = round(100*counts["same"]/len(rows), 3) if rows else ""
            writer.writerow([m, len(rows), *[counts[k] for k in keys], rate])


if __name__ == "__main__":
    main()
