"""Tune-only calibration of the appearance thresholds tau_veto (F3) and tau_refind (B).

  python calibrate.py --cache runs/v2/cache/old640/tune   # writes results/v2/old640/calibration.json
Pairs come from tune detections matched to GT (Hungarian, IoU >= 0.5, class 1 flag 1), compared against each
identity's EMA memory (alpha 0.10, as in the tracker). Distances are cosine distances 1 - cos.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from cache_v2 import MOT17, MOT20, load_split
from detector_v2 import iou_matrix

ROOT = Path(__file__).resolve().parent
GAP = 5  # unmatched frames before a reappearance counts as a re-find pair


def gt_matches(seq, gt_by_frame):
    """Per local frame: {detection index: GT id} for detections with a non-zero feature."""
    result = []
    for i, (boxes, feats) in enumerate(zip(seq.boxes, seq.feats)):
        rows = gt_by_frame.get(seq.first + i, np.zeros((0, 9)))
        rows = rows[(rows[:, 6] == 1) & (rows[:, 7] == 1)]
        keep = np.flatnonzero(np.any(feats, axis=1))
        mapping = {}
        if len(rows) and len(keep):
            gt_xyxy = np.c_[rows[:, 2:4], rows[:, 2:4] + rows[:, 4:6]]
            iou = iou_matrix(gt_xyxy, boxes[keep, :4])
            iou = np.where(iou >= .5 - 1e-9, iou, 0.)
            for a, b in zip(*linear_sum_assignment(iou, maximize=True)):
                if iou[a, b] > 0:
                    mapping[int(keep[b])] = int(rows[a, 1])
        result.append(mapping)
    return result


def pairs(seq, matches, alpha=.10):
    memory, last = {}, {}
    out = {"veto_pos": [], "refind_pos": [], "neg": []}
    for t, (feats, mapping) in enumerate(zip(seq.feats, matches)):
        present = {g: feats[j] for j, g in mapping.items()}
        for g, f in present.items():
            if g not in memory:
                continue
            d = 1 - float(f @ memory[g])
            if last[g] == t - 1:
                out["veto_pos"].append(d)
            elif t - last[g] - 1 >= GAP:
                out["refind_pos"].append(d)
            out["neg"] += [1 - float(present[h] @ memory[g]) for h in present if h != g]
        for g, f in present.items():
            mixed = (1 - alpha) * memory[g] + alpha * f if g in memory else f
            memory[g] = mixed / max(np.linalg.norm(mixed), 1e-12)
            last[g] = t
    return {k: np.asarray(v, float) for k, v in out.items()}


def thresholds(all_pairs):
    tau_refind = float(np.percentile(all_pairs["neg"], 1))
    return dict(tau_veto=float(np.percentile(all_pairs["veto_pos"], 99)), tau_refind=tau_refind,
                refind_pos_accept=float(np.mean(all_pairs["refind_pos"] <= tau_refind)) if len(all_pairs["refind_pos"]) else None,
                counts={k: int(len(v)) for k, v in all_pairs.items()})


def gt_rows(name):
    root = MOT20 if name.startswith("MOT20") else MOT17
    rows = np.loadtxt(root / name / "gt/gt.txt", delimiter=",", ndmin=2)
    return {int(f): rows[rows[:, 0] == f] for f in np.unique(rows[:, 0])}


def calibrate_cache(cache):
    """Calibrate on a tune cache; writes results/v2/{tag}/calibration.json where tag is the cache's parent folder."""
    from replay_v2 import require_tune
    cache = Path(cache)
    require_tune(cache)
    collected = {"veto_pos": [], "refind_pos": [], "neg": []}
    for name, seq in load_split(cache).items():
        p = pairs(seq, gt_matches(seq, gt_rows(name)))
        for k in collected:
            collected[k].append(p[k])
    result = thresholds({k: np.concatenate(v) for k, v in collected.items()})
    result["calibration_source"] = str(cache)
    out = ROOT / "results/v2" / cache.parent.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration.json").write_text(json.dumps(result, indent=2))
    print("CALIBRATION", json.dumps(result))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    calibrate_cache(parser.parse_args().cache)


if __name__ == "__main__":
    main()
