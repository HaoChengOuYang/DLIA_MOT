"""Exp I-b (#5 OCM + #2 MOT17-1280 combo):
  - Sweep OC-SORT observation-centric direction consistency (ocm_weight) on MOT17 tune.
  - Evaluate m1280 + d35 + NSA (and + OCM if locked > 0) on MOT17 test and MOT20.
"""
import json
import shutil
from pathlib import Path

import numpy as np
from ultralytics.trackers.utils import matching

from detector_modes import CHUNK, load_chunk, sequences
from detector_strengthening import windows
from eval_b0 import evaluate
from exp_h_acc import EnhancedCMCConditionalTracker, load_locks
from optimize import write
from run_b1 import ROOT, Boxes

RUNS = ROOT / "runs/exp_i_ocm"
OUT = ROOT / "results/exp_i_ocm"


class OCMEnhancedTracker(EnhancedCMCConditionalTracker):
    """Adds OC-SORT observation-centric motion direction consistency to first_costs."""

    def __init__(self, *args, ocm_weight=0.0, ocm_min_disp=2.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.ocm_weight = float(ocm_weight)
        self.ocm_min_disp = float(ocm_min_disp)
        self.prev_obs = {}  # tid -> (cx, cy)
        self.last_obs = {}  # tid -> (cx, cy)

    def _center(self, tlwh):
        return np.array([tlwh[0] + 0.5 * tlwh[2], tlwh[1] + 0.5 * tlwh[3]], dtype=np.float32)

    def first_costs(self, strack_pool, detections):
        costs = super().first_costs(strack_pool, detections)
        if self.ocm_weight <= 0.0 or not strack_pool or not detections:
            return costs

        spatial = matching.iou_distance(strack_pool, detections)
        det_centers = np.asarray([self._center(d.tlwh) for d in detections], dtype=np.float32)
        for i, track in enumerate(strack_pool):
            tid = track.track_id
            p0 = self.prev_obs.get(tid)
            p1 = self.last_obs.get(tid)
            if p0 is None or p1 is None:
                continue
            v_trk = p1 - p0
            n_trk = float(np.linalg.norm(v_trk))
            if n_trk < self.ocm_min_disp:
                continue
            u_trk = v_trk / n_trk
            valid_idx = np.flatnonzero(spatial[i] <= 0.9)
            if not len(valid_idx):
                continue
            v_det = det_centers[valid_idx] - p1[None, :]
            n_det = np.linalg.norm(v_det, axis=1)
            ok = n_det >= self.ocm_min_disp
            if not np.any(ok):
                continue
            j_ok = valid_idx[ok]
            cos_sim = np.clip((v_det[ok] / n_det[ok, None]) @ u_trk, -1.0, 1.0)
            ocm_cost = 0.5 * (1.0 - cos_sim)
            costs[i, j_ok] += self.ocm_weight * ocm_cost
        return costs

    def update(self, boxes, image):
        output = super().update(boxes, image)
        for track in self.tracked_stracks:
            if track.frame_id != self.frame_id:
                continue
            tid = track.track_id
            cur = self._center(track.tlwh)
            if tid in self.last_obs:
                self.prev_obs[tid] = self.last_obs[tid]
            self.last_obs[tid] = cur
        live = {t.track_id for t in self.tracked_stracks + self.lost_stracks}
        self.prev_obs = {k: v for k, v in self.prev_obs.items() if k in live}
        self.last_obs = {k: v for k, v in self.last_obs.items() if k in live}
        return output


def single_npz_loader(cache_dir):
    def load(name, n):
        with np.load(cache_dir / f"{name}.npz", allow_pickle=False) as z:
            dets, vecs, offs = z["boxes"], z["vectors"], z["offsets"]
        for i in range(n):
            yield i, dets[offs[i]:offs[i + 1]], vecs[offs[i]:offs[i + 1]]
    return load


def chunk_npz_loader(cache_dir):
    def load(name, n):
        for lo in range(0, n, CHUNK):
            cnt = min(CHUNK, n - lo)
            b, f, o = load_chunk(cache_dir / f"{name}_{lo + 1:06}.npz", cnt)
            for j in range(cnt):
                yield lo + j, b[o[j]:o[j + 1]], f[o[j]:o[j + 1]]
    return load


def eval_arm(tag, split, dataset, seq_specs, loader, warp_dir, ocm_weight, density_switch=35, nsa_kalman=True):
    cfg, assoc_lock, fast_lock, exp_c, _ = load_locks()
    p3 = exp_c["P3_fastcond"]
    work = RUNS / "eval" / split / tag
    arm_cache = work / "arm_rows.json"
    if arm_cache.exists():
        print(f"[skip] {split}/{tag}", flush=True)
        return json.loads(arm_cache.read_text())

    lengths = {name: n for name, n in seq_specs}
    if split == "tune":
        gt_base = ROOT / "runs/b0/tune/all"
    elif dataset == "MOT17":
        gt_base = ROOT / "runs/b0/test/all"
    else:
        gt_base = ROOT / "runs/mot20"

    for name in lengths:
        gt = Path(f"gt/{name}/gt/gt.txt")
        (work / gt).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(gt_base / gt, work / gt)

    t_cfg = json.loads(json.dumps(cfg))
    t_cfg["tracker"]["track_high_thresh"] = p3["track_high_thresh"]
    t_cfg["tracker"]["new_track_thresh"] = p3["new_track_thresh"]
    t_cfg["weight"] = p3["weight"]

    for name, n in seq_specs:
        tracker = OCMEnhancedTracker(
            t_cfg,
            clear_iou=fast_lock["clear_iou"],
            refresh_stride=fast_lock["refresh_stride"],
            conditional=True,
            gmc=None,
            nsa_kalman=nsa_kalman,
            density_switch=density_switch,
            base_th=p3["track_high_thresh"],
            base_w=p3["weight"],
            dense_th=0.25,
            dense_w=0.25,
            ocm_weight=ocm_weight,
        )
        tracker.policy_name = assoc_lock["policy"]
        warps = np.load(warp_dir / f"{name}.npy")
        dest = work / "trackers" / "P3" / "data" / f"{name}.txt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w") as stream:
            for frame_idx, det, feat in loader(name, n):
                tracker.features = feat
                tracker.current_warp = warps[frame_idx]
                for x, y, r, b, tid, score, *_ in tracker.update(Boxes(det, (1, 1)), None):
                    stream.write(
                        f"{frame_idx + 1},{int(tid)},{x:.4f},{y:.4f},{r - x:.4f},{b - y:.4f},{score:.6f},-1,-1,-1\n"
                    )

    res = evaluate(work, lengths, "P3", benchmark=dataset)
    rows = [dict(split=split, dataset=dataset, variant=tag, ocm_weight=ocm_weight, **r) for r in res]
    arm_cache.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    comb = [r for r in rows if r["sequence"] == "COMBINED_SEQ"][0]
    print(f"[{split}] {tag:24s} | HOTA={comb['HOTA']:.4f} IDF1={comb['IDF1']:.4f} MOTA={comb['MOTA']:.4f} IDSW={comb['IDSW']}", flush=True)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tune_specs = [(name, n) for name, n, _ in windows("tune")]
    mot17_specs = [(name, n) for name, n, _, _ in sequences("MOT17")]
    mot20_specs = [(name, n) for name, n, _, _ in sequences("MOT20")]

    tune_c960 = ROOT / "runs/exp_h/tune_cache_m_960"
    tune_w960 = ROOT / "runs/exp_h/tune_warps_m_960_d4"

    tune_rows = []
    for ow in (0.0, 0.05, 0.10, 0.15, 0.20):
        rows = eval_arm(f"ocm_{ow:.2f}", "tune", "MOT17", tune_specs, single_npz_loader(tune_c960), tune_w960, ow)
        tune_rows.append([r for r in rows if r["sequence"] == "COMBINED_SEQ"][0])
    write(OUT / "tune.csv", tune_rows)

    best_tune = max(tune_rows, key=lambda r: (r["HOTA"], r["IDF1"], r["MOTA"], -r["IDSW"]))
    best_ow = float(best_tune["ocm_weight"])
    base_tune = tune_rows[0]
    print(f"LOCKED ocm_weight={best_ow} (HOTA {base_tune['HOTA']:.4f} -> {best_tune['HOTA']:.4f})", flush=True)

    m17_c960 = ROOT / "runs/exp_e/cache/MOT17/960"
    m17_w960 = ROOT / "runs/exp_e/warps/MOT17_d4"
    m17_c1280 = ROOT / "runs/exp_h/test_cache_m_1280"
    m17_w1280 = ROOT / "runs/exp_h/test_warps_m_1280_d4"
    m20_c960 = ROOT / "runs/exp_e/cache/MOT20/960"
    m20_w960 = ROOT / "runs/exp_e/warps/MOT20_d4"

    mot17_rows = []
    mot20_rows = []

    # #2: m1280 + d35 + NSA (always evaluate)
    mot17_rows.extend(eval_arm("m1280_d35_nsa", "test", "MOT17", mot17_specs, single_npz_loader(m17_c1280), m17_w1280, 0.0))

    # #5: OCM on MOT17 test + MOT20 (only if locked best_ow > 0)
    if best_ow > 0.0:
        mot17_rows.extend(eval_arm(f"m960_d35_nsa_ocm{best_ow:.2f}", "test", "MOT17", mot17_specs, chunk_npz_loader(m17_c960), m17_w960, best_ow))
        mot17_rows.extend(eval_arm(f"m1280_d35_nsa_ocm{best_ow:.2f}", "test", "MOT17", mot17_specs, single_npz_loader(m17_c1280), m17_w1280, best_ow))
        mot20_rows.extend(eval_arm(f"m960_d35_nsa_ocm{best_ow:.2f}", "mot20", "MOT20", mot20_specs, chunk_npz_loader(m20_c960), m20_w960, best_ow))

    write(OUT / "mot17_metrics.csv", mot17_rows)
    if mot20_rows:
        write(OUT / "mot20_metrics.csv", mot20_rows)

    summary = {
        "locked_ocm_weight": best_ow,
        "base_tune": base_tune,
        "best_tune": best_tune,
        "mot17_combined": [r for r in mot17_rows if r["sequence"] == "COMBINED_SEQ"],
        "mot20_combined": [r for r in mot20_rows if r["sequence"] == "COMBINED_SEQ"],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {OUT / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
