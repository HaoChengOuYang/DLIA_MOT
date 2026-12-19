"""Exp P2-v2: Upgraded Occlusion-Aware Feature Protection (PROP 2 v2) ablation.

Pure-CPU replay on existing caches (zero detector/ReID inference):
  - B1_CMC          : standard EMA (control)
  - P2_orig         : original run_p2.py symmetric IoU + defer-init policy
  - P2_asym_ioa     : asymmetric IoA + bottom-edge y2 depth ordering ("A behind B"), no init defer
  - P2_asym_gallery : asym_ioa + clean-frame feature gallery (up to 5 vectors)
  - P3_imm_best_p2  : locked P1_C_imm_v2 + tune-selected best P2 variant

Strict zero-leakage protocol:
  - Select best_p2 strictly on MOT17 tune (tune_old640 + tune_m960).
  - Evaluate all arms on held-out old640_test, m960_test, and mot20_m960.
"""
import copy
import json
import shutil
from collections import Counter, deque

import numpy as np
from ultralytics.trackers.utils import matching

from detector_modes import sequences
from detector_strengthening import windows
from exp_p1_final import FinalProp1Tracker, load_mot20_m960_seq, seq_fps_any
from exp_p1_v2 import evaluate_rich, load_m960_seq, load_old640_seq
from optimize import write
from run_b1 import ROOT, Boxes, association_cost
from run_p2 import POLICY as ORIG_POLICY, overlap_risk, update_policy

RUNS = ROOT / "runs/exp_p2_v2"
OUT = ROOT / "results/exp_p2_v2"

ASYM_SLOW_IOA = 0.15
ASYM_FREEZE_IOA = 0.35
GALLERY_MAXLEN = 5
GALLERY_STRIDE = 5


def asymmetric_occlusion_risk(boxes, threshold):
    """For each high-conf detection i, compute max IoA(i, j) only from foreground j (y2[j] >= y2[i] - 0.05 * h[i])."""
    risk = np.zeros(len(boxes), dtype=np.float32)
    selected = np.flatnonzero(boxes.conf >= threshold)
    if len(selected) < 2:
        return risk
    xy = np.asarray(boxes.xyxy[selected], dtype=np.float32)
    h = np.maximum(1.0, xy[:, 3] - xy[:, 1])
    y2 = xy[:, 3]
    lt = np.maximum(xy[:, None, :2], xy[None, :, :2])
    rb = np.minimum(xy[:, None, 2:], xy[None, :, 2:])
    inter = np.maximum(0.0, rb - lt).prod(axis=2)
    area = np.maximum(1e-9, (xy[:, 2] - xy[:, 0]) * (xy[:, 3] - xy[:, 1]))
    ioa = inter / area[:, None]
    # j occludes i only if j is in front (lower or nearly equal foot line y2)
    depth_mask = y2[None, :] >= (y2[:, None] - 0.05 * h[:, None])
    np.fill_diagonal(depth_mask, False)
    risk[selected] = (ioa * depth_mask).max(axis=1)
    return risk


class Prop2V2Tracker(FinalProp1Tracker):
    """Combines FinalProp1Tracker (B1_CMC or P1_C_imm_v2) with selectable PROP 2 protection."""

    def __init__(self, cfg, p2_mode="none", p1_variant="B1_CMC", fps=30.0):
        super().__init__(cfg, variant=p1_variant, fps=fps)
        self.p2_mode = p2_mode
        self.p1_variant = p1_variant
        self.risk = np.empty(0, dtype=np.float32)
        self.p2_counts = Counter()
        self.gallery = {}
        self.gallery_last_frame = {}

    def memory_rate(self, track):
        if self.p2_mode == "none":
            self.p2_counts["normal"] += 1
            return self.alpha
        val = float(self.risk[track.idx]) if track.idx < len(self.risk) else 0.0
        tid = track.track_id
        if self.p2_mode == "orig":
            action, rate = update_policy(val, tid in self.memory, self.alpha, ORIG_POLICY)
            self.p2_counts[action] += 1
            return rate
        # asym_ioa / asym_gallery: never defer initial memory
        if tid not in self.memory:
            self.p2_counts["normal"] += 1
            return self.alpha
        if val >= ASYM_FREEZE_IOA:
            self.p2_counts["freeze"] += 1
            return 0.0
        if val >= ASYM_SLOW_IOA:
            self.p2_counts["slow"] += 1
            return self.alpha * 0.5
        self.p2_counts["normal"] += 1
        return self.alpha

    def first_costs(self, strack_pool, detections):
        if self.p2_mode != "asym_gallery":
            return super().first_costs(strack_pool, detections)
        costs = self.get_dists(strack_pool, detections)
        if strack_pool and detections and self.base_weight > 0.0:
            spatial = matching.iou_distance(strack_pool, detections)
            feats = self.features[[d.idx for d in detections]]
            has_feat = np.any(feats, axis=1)
            for i, track in enumerate(strack_pool):
                old = self.memory.get(track.track_id)
                if old is None:
                    continue
                valid = (spatial[i] <= 0.9) & has_feat
                if np.any(valid):
                    f_val = feats[valid]
                    app = (1.0 - np.clip(f_val @ old, -1.0, 1.0)) / 2.0
                    gal = self.gallery.get(track.track_id)
                    if gal:
                        g_mat = np.stack(gal, axis=0)
                        g_sim = np.max(np.clip(f_val @ g_mat.T, -1.0, 1.0), axis=1)
                        app_gal = (1.0 - g_sim) / 2.0
                        app = np.minimum(app, app_gal)
                    costs[i, valid] = association_cost(
                        costs[i, valid], app, self.base_weight, self.policy_name, self.args.match_thresh
                    )
        return costs

    def update(self, boxes, image):
        if self.p2_mode == "orig":
            self.risk = overlap_risk(boxes, self.args.track_high_thresh)
        elif self.p2_mode in ("asym_ioa", "asym_gallery"):
            self.risk = asymmetric_occlusion_risk(boxes, self.args.track_high_thresh)
        else:
            self.risk = np.zeros(len(boxes), dtype=np.float32)

        output = super().update(boxes, image)

        if self.p2_mode == "asym_gallery":
            live = {t.track_id for t in self.tracked_stracks + self.lost_stracks}
            for tr in self.tracked_stracks:
                if tr.frame_id != self.frame_id:
                    continue
                if tr.idx >= len(self.features) or tr.idx >= len(self.risk):
                    continue
                vec = self.features[tr.idx]
                if not np.any(vec):
                    continue
                if float(self.risk[tr.idx]) >= ASYM_SLOW_IOA:
                    continue
                tid = tr.track_id
                last_f = self.gallery_last_frame.get(tid, -999)
                if tid not in self.gallery or (self.frame_id - last_f) >= GALLERY_STRIDE:
                    if tid not in self.gallery:
                        self.gallery[tid] = deque(maxlen=GALLERY_MAXLEN)
                    self.gallery[tid].append(vec.copy())
                    self.gallery_last_frame[tid] = self.frame_id
            self.gallery = {k: v for k, v in self.gallery.items() if k in live}
            self.gallery_last_frame = {k: v for k, v in self.gallery_last_frame.items() if k in live}

        return output


def eval_arm(bench_name, dataset, split, seq_specs, loader_fn, base_cfg, arm_name, p2_mode, p1_variant):
    work = RUNS / "eval" / bench_name / arm_name
    gt_base = ROOT / (
        "runs/b0/tune/all" if (dataset == "MOT17" and split == "tune")
        else "runs/b0/test/all" if dataset == "MOT17"
        else "runs/mot20"
    )
    lengths = {}
    counts = Counter()
    for name, n in seq_specs:
        lengths[name] = n
        gt_dest = work / f"gt/{name}/gt/gt.txt"
        gt_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(gt_base / f"gt/{name}/gt/gt.txt", gt_dest)

        fps = seq_fps_any(dataset, name)
        tracker = Prop2V2Tracker(base_cfg, p2_mode=p2_mode, p1_variant=p1_variant, fps=fps)
        dest = work / f"trackers/P2/data/{name}.txt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", encoding="utf-8") as stream:
            for idx, det, feat, warp in loader_fn(split, name, n):
                tracker.features = feat
                tracker.current_warp = warp
                for x, y, r, b, tid, score, *_ in tracker.update(Boxes(det, (1, 1)), None):
                    stream.write(f"{idx + 1},{int(tid)},{x:.4f},{y:.4f},{r - x:.4f},{b - y:.4f},{score:.6f},-1,-1,-1\n")
        counts.update(tracker.p2_counts)

    rows = evaluate_rich(work, lengths, "P2", benchmark=dataset)
    comb = dict(benchmark=bench_name, dataset=dataset, split=split, variant=arm_name, **rows[-1])
    total_act = sum(counts.values()) or 1
    diag = {
        "counts": dict(counts),
        "freeze_pct": round(100.0 * counts.get("freeze", 0) / total_act, 2),
        "slow_pct": round(100.0 * counts.get("slow", 0) / total_act, 2),
        "defer_pct": round(100.0 * counts.get("defer", 0) / total_act, 2),
    }
    print(
        f"[{bench_name:12s}] {arm_name:18s} | HOTA={comb['HOTA']:6.2f} AssA={comb['AssA']:6.2f} "
        f"IDF1={comb['IDF1']:6.2f} MOTA={comb['MOTA']:6.2f} IDSW={comb['IDSW']:5d} "
        f"[frz={diag['freeze_pct']:4.1f}% slw={diag['slow_pct']:4.1f}% dfr={diag['defer_pct']:4.1f}%]",
        flush=True,
    )
    return comb, diag


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw_cfg = json.loads((ROOT / "results/association/test_inputs.json").read_text())
    assoc_lock = json.loads((ROOT / "results/association/locked.json").read_text())
    exp_c = json.loads((ROOT / "results/exp_c/locked.json").read_text())
    p3 = exp_c["P3_fastcond"]

    cfg_old = copy.deepcopy(raw_cfg)
    cfg_old["weight"] = assoc_lock["weight"]
    cfg_old["policy"] = assoc_lock["policy"]

    cfg_m = copy.deepcopy(raw_cfg)
    cfg_m["tracker"]["track_high_thresh"] = p3["track_high_thresh"]
    cfg_m["tracker"]["new_track_thresh"] = p3["new_track_thresh"]
    cfg_m["weight"] = p3["weight"]
    cfg_m["policy"] = assoc_lock["policy"]

    cfg_m20 = copy.deepcopy(raw_cfg)
    cfg_m20["tracker"]["track_high_thresh"] = 0.25
    cfg_m20["tracker"]["new_track_thresh"] = 0.25
    cfg_m20["weight"] = 0.25
    cfg_m20["policy"] = assoc_lock["policy"]

    tune_specs = [(n, l) for n, l, _ in windows("tune")]
    test_specs = [(n, l) for n, l, _, _ in sequences("MOT17")]
    m20_specs = [(n, l) for n, l, _, _ in sequences("MOT20")]

    p2_arms = [
        ("B1_CMC", "none", "B1_CMC"),
        ("P2_orig", "orig", "B1_CMC"),
        ("P2_asym_ioa", "asym_ioa", "B1_CMC"),
        ("P2_asym_gallery", "asym_gallery", "B1_CMC"),
    ]

    all_rows = []
    diagnostics = {}

    # 1. Tune selection strictly on MOT17 tune
    tune_benches = [
        ("tune_old640", "MOT17", "tune", tune_specs, load_old640_seq, cfg_old),
        ("tune_m960", "MOT17", "tune", tune_specs, load_m960_seq, cfg_m),
    ]
    tune_hota = {name: [] for name, _, _ in p2_arms}
    for bname, ds, sp, specs, lfn, bcfg in tune_benches:
        for arm_name, p2_mode, p1_var in p2_arms:
            row, diag = eval_arm(bname, ds, sp, specs, lfn, bcfg, arm_name, p2_mode, p1_var)
            all_rows.append(row)
            diagnostics[f"{bname}/{arm_name}"] = diag
            tune_hota[arm_name].append(row["HOTA"])

    candidates = [a for a, _, _ in p2_arms if a != "B1_CMC"]
    best_arm = max(candidates, key=lambda a: float(np.mean(tune_hota[a])))
    best_mode = next(m for a, m, _ in p2_arms if a == best_arm)
    print(f"\n[tune lock] best_p2={best_arm} (mode={best_mode}) mean_tune_HOTA={np.mean(tune_hota[best_arm]):.4f}\n", flush=True)

    # 2. Held-out test evaluation (including P1_C_imm_v2 + best_p2)
    test_arms = p2_arms + [(f"P3_imm+{best_arm}", best_mode, "P1_C_imm_v2")]
    test_benches = [
        ("old640_test", "MOT17", "test", test_specs, load_old640_seq, cfg_old),
        ("m960_test", "MOT17", "test", test_specs, load_m960_seq, cfg_m),
        ("mot20_m960", "MOT20", "all", m20_specs, load_mot20_m960_seq, cfg_m20),
    ]
    for bname, ds, sp, specs, lfn, bcfg in test_benches:
        for arm_name, p2_mode, p1_var in test_arms:
            row, diag = eval_arm(bname, ds, sp, specs, lfn, bcfg, arm_name, p2_mode, p1_var)
            all_rows.append(row)
            diagnostics[f"{bname}/{arm_name}"] = diag

    write(OUT / "comparison.csv", all_rows)

    summary = {
        "tune_mean_hota": {a: round(float(np.mean(v)), 4) for a, v in tune_hota.items()},
        "best_p2_arm": best_arm,
        "best_p2_mode": best_mode,
        "params": {
            "asym_slow_ioa": ASYM_SLOW_IOA,
            "asym_freeze_ioa": ASYM_FREEZE_IOA,
            "gallery_maxlen": GALLERY_MAXLEN,
            "gallery_stride": GALLERY_STRIDE,
        },
        "diagnostics": diagnostics,
        "rows": all_rows,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[done] Saved {OUT / 'comparison.csv'} and {OUT / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
