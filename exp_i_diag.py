"""Exp I-a (#6a): Stratified FN/FP error diagnosis on MOT17 test (m960 vs m1280)."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from detector_modes import sequences
from optimize import write
from run_b1 import ROOT

OUT = ROOT / "results/exp_i_diag"
DISTRACTOR_CLASSES = {2, 7, 8, 12}

ARMS = {
    "m960_p3cd": ROOT / "runs/exp_e/eval/MOT17/P3_fastcond_cd/trackers/P3/data",
    "m1280_p3cd": ROOT / "runs/exp_h/eval/test/h1_m1280_base/trackers/P3/data",
}


def iou_matrix(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0.0, None).prod(axis=2)
    area_a = np.clip(a[:, 2:] - a[:, :2], 0.0, None).prod(axis=1)
    area_b = np.clip(b[:, 2:] - b[:, :2], 0.0, None).prod(axis=1)
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def height_bin(h):
    if h < 60:
        return "small_<60"
    if h < 140:
        return "medium_60_140"
    return "large_>=140"


def vis_bin(v):
    if v < 0.25:
        return "heavy_occ_<0.25"
    if v < 0.60:
        return "partial_occ_0.25_0.60"
    return "clear_>=0.60"


def conf_bin(c):
    if c < 0.45:
        return "low_0.25_0.45"
    if c < 0.65:
        return "mid_0.45_0.65"
    return "high_>=0.65"


def load_mot_txt(path):
    if not path.exists() or path.stat().st_size == 0:
        return {}
    arr = np.loadtxt(path, delimiter=",", ndmin=2)
    out = {}
    for f in np.unique(arr[:, 0]).astype(int):
        out[int(f)] = arr[arr[:, 0] == f]
    return out


def diagnose_arm(arm_name, track_dir):
    fn_h = Counter()
    fn_v = Counter()
    fn_hv = Counter()
    pos_h = Counter()
    pos_v = Counter()
    fp_h = Counter()
    fp_c = Counter()
    fp_hc = Counter()
    totals = Counter()

    gt_dir = ROOT / "runs/b0/test/all/gt"
    for name, n, _, _ in sequences("MOT17"):
        gt_by_f = load_mot_txt(gt_dir / name / "gt/gt.txt")
        pr_by_f = load_mot_txt(track_dir / f"{name}.txt")
        for frame in range(1, n + 1):
            gt_f = gt_by_f.get(frame, np.zeros((0, 9)))
            pr_f = pr_by_f.get(frame, np.zeros((0, 10)))

            pos_mask = (gt_f[:, 6] == 1) & (gt_f[:, 7] == 1)
            ign_mask = ((gt_f[:, 6] == 0) & (gt_f[:, 7] == 1)) | np.isin(gt_f[:, 7].astype(int), list(DISTRACTOR_CLASSES))
            eval_gt = gt_f[pos_mask | ign_mask]
            eval_is_pos = np.r_[np.ones(pos_mask.sum(), dtype=bool), np.zeros(ign_mask.sum(), dtype=bool)]

            for g in gt_f[pos_mask]:
                pos_h[height_bin(g[5])] += 1
                pos_v[vis_bin(g[8])] += 1
                totals["positives"] += 1

            matched_gt = set()
            matched_pr = set()
            if len(eval_gt) and len(pr_f):
                g_xyxy = np.c_[eval_gt[:, 2:4], eval_gt[:, 2:4] + eval_gt[:, 4:6]]
                p_xyxy = np.c_[pr_f[:, 2:4], pr_f[:, 2:4] + pr_f[:, 4:6]]
                scores = iou_matrix(g_xyxy, p_xyxy)
                # Prefer matching positives with same IoU threshold 0.50 (TrackEval-consistent)
                scores = np.where(scores >= 0.50 - 1e-9, scores, 0.0)
                for i, j in zip(*linear_sum_assignment(scores, maximize=True)):
                    if scores[i, j] <= 0:
                        continue
                    matched_gt.add(i)
                    matched_pr.add(j)
                    if eval_is_pos[i]:
                        totals["tp"] += 1
                    else:
                        totals["ignored"] += 1

            for i in range(len(eval_gt)):
                if eval_is_pos[i] and i not in matched_gt:
                    g = eval_gt[i]
                    hb, vb = height_bin(g[5]), vis_bin(g[8])
                    fn_h[hb] += 1
                    fn_v[vb] += 1
                    fn_hv[(hb, vb)] += 1
                    totals["fn"] += 1

            for j in range(len(pr_f)):
                if j not in matched_pr:
                    p = pr_f[j]
                    hb, cb = height_bin(p[5]), conf_bin(p[6])
                    fp_h[hb] += 1
                    fp_c[cb] += 1
                    fp_hc[(hb, cb)] += 1
                    totals["fp"] += 1

    rows = []
    for k in ("small_<60", "medium_60_140", "large_>=140"):
        pos = pos_h[k]
        fn = fn_h[k]
        rows.append(dict(arm=arm_name, error_type="FN", dim="height", bucket=k,
                         count=fn, pct_of_error=round(100 * fn / max(1, totals["fn"]), 2),
                         denom=pos, rate_pct=round(100 * fn / max(1, pos), 2)))
    for k in ("heavy_occ_<0.25", "partial_occ_0.25_0.60", "clear_>=0.60"):
        pos = pos_v[k]
        fn = fn_v[k]
        rows.append(dict(arm=arm_name, error_type="FN", dim="visibility", bucket=k,
                         count=fn, pct_of_error=round(100 * fn / max(1, totals["fn"]), 2),
                         denom=pos, rate_pct=round(100 * fn / max(1, pos), 2)))
    for k in ("small_<60", "medium_60_140", "large_>=140"):
        fp = fp_h[k]
        rows.append(dict(arm=arm_name, error_type="FP", dim="height", bucket=k,
                         count=fp, pct_of_error=round(100 * fp / max(1, totals["fp"]), 2),
                         denom=totals["fp"], rate_pct=""))
    for k in ("low_0.25_0.45", "mid_0.45_0.65", "high_>=0.65"):
        fp = fp_c[k]
        rows.append(dict(arm=arm_name, error_type="FP", dim="conf", bucket=k,
                         count=fp, pct_of_error=round(100 * fp / max(1, totals["fp"]), 2),
                         denom=totals["fp"], rate_pct=""))

    detail = {
        "totals": dict(totals),
        "fn_by_height_vis": {f"{hb}|{vb}": c for (hb, vb), c in sorted(fn_hv.items())},
        "fp_by_height_conf": {f"{hb}|{cb}": c for (hb, cb), c in sorted(fp_hc.items())},
    }
    return rows, detail


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows = []
    summary = {}
    for arm, tdir in ARMS.items():
        if not tdir.is_dir():
            print(f"[skip] missing {tdir}", flush=True)
            continue
        rows, detail = diagnose_arm(arm, tdir)
        all_rows.extend(rows)
        summary[arm] = detail
        print(f"=== {arm} === totals={detail['totals']}", flush=True)
        for r in rows:
            print(f"  {r['error_type']} {r['dim']:10s} {r['bucket']:22s} | cnt={r['count']:6d} ({r['pct_of_error']:5.2f}%) rate={r['rate_pct']}", flush=True)

    write(OUT / "diagnosis.csv", all_rows)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {OUT / 'diagnosis.csv'} and {OUT / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
