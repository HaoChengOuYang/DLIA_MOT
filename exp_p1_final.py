"""Exp P1-Final: Fix IMM logdet/damping bias, evaluate the 3 finalist PROP 1 candidates
across all 5 benchmarks (old640, m960, m960@15fps, m1280, MOT20@m960), and lock ONE
best, most stable PROP 1 version as the final decision.
"""
import configparser
import copy
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from ultralytics.trackers.utils import matching
from ultralytics.trackers.utils.kalman_filter import KalmanFilterXYAH

from detector_modes import CHUNK, load_chunk, sequences
from detector_strengthening import windows
from exp_d_cmc import multi_gmc_xyah
from exp_p1_v2 import (
    MOVING_SEQS,
    STATIC_SEQS,
    MotionV2Tracker,
    evaluate_rich,
    load_m960_seq,
    load_old640_seq,
    seq_fps,
)
from exp_p1_v3 import MotionV3
from optimize import write
from run_b1 import ROOT, Boxes, association_cost

RUNS = ROOT / "runs/exp_p1_final"
OUT = ROOT / "results/exp_p1_final"


def seq_fps_any(dataset, name):
    folder = ROOT / ("data/raw/MOT17/train" if dataset == "MOT17" else "data/raw/MOT20/train") / name
    cfg = configparser.ConfigParser()
    cfg.read(folder / "seqinfo.ini")
    return cfg["Sequence"].getfloat("frameRate")


class IMMFilterV2:
    """Fixed 3-mode IMM filter in XYAH space:
      - Uses Mahalanobis innovation likelihood (-0.5 * maha, removing logdet bias toward small-Q CP).
      - Applies gentle speed-consistency prior so CP only dominates when ||v||/h < 0.010 * scale.
      - Uses conservative Q scales (0.7, 1.0, 1.8) and fps-scaled Mode-0 damping.
    """

    def __init__(self, mean, cov, kf: KalmanFilterXYAH, fps=30.0):
        self.kf = kf
        self.scale = 30.0 / max(1.0, float(fps))
        self.means = [mean.astype(np.float64).copy() for _ in range(3)]
        self.covs = [cov.astype(np.float64).copy() for _ in range(3)]
        self.mu = np.array([0.15, 0.70, 0.15], dtype=np.float64)
        self.Pi = np.array([
            [0.85, 0.10, 0.05],
            [0.05, 0.85, 0.10],
            [0.05, 0.15, 0.80],
        ], dtype=np.float64)
        self.q_scales = (0.7, 1.0, 1.8)
        # fps-aware damping so lower FPS is not over-damped
        self.cp_damp = float(0.4 ** (1.0 / max(1.0, self.scale)))
        self.eye8 = np.eye(8, dtype=np.float64) * 1e-4

    def _fuse(self):
        mean = sum(w * m for w, m in zip(self.mu, self.means))
        cov = np.zeros((8, 8), dtype=np.float64)
        for w, m, c in zip(self.mu, self.means, self.covs):
            d = (m - mean)[:, None]
            cov += w * (c + d @ d.T)
        cov = 0.5 * (cov + cov.T) + self.eye8
        return mean.astype(np.float32), cov.astype(np.float32)

    def warp(self, H):
        R = H[:2, :2].astype(np.float64)
        t = H[:2, 2].astype(np.float64)
        sy = max(1e-6, float(np.linalg.norm(R[:, 1])))
        sx = max(1e-6, float(np.linalg.norm(R[:, 0])))
        a_scale = sx / sy
        M = np.eye(8, dtype=np.float64)
        M[0:2, 0:2] = R
        M[4:6, 4:6] = R
        M[2, 2] = a_scale
        M[6, 6] = a_scale
        M[3, 3] = sy
        M[7, 7] = sy
        for k in range(3):
            self.means[k] = M @ self.means[k]
            self.means[k][:2] += t
            self.covs[k] = M @ self.covs[k] @ M.T + self.eye8

    def predict(self):
        c_bar = np.maximum(self.Pi.T @ self.mu, 1e-9)
        mix_means, mix_covs = [], []
        for j in range(3):
            w_ij = (self.Pi[:, j] * self.mu) / c_bar[j]
            m0 = sum(w_ij[i] * self.means[i] for i in range(3))
            c0 = np.zeros((8, 8), dtype=np.float64)
            for i in range(3):
                d = (self.means[i] - m0)[:, None]
                c0 += w_ij[i] * (self.covs[i] + d @ d.T)
            mix_means.append(m0)
            mix_covs.append(c0)

        for j in range(3):
            m = mix_means[j].copy()
            c = mix_covs[j].copy()
            if j == 0:
                m[4:6] *= self.cp_damp
                m[6:8] *= 0.50
            m_pred, c_pred = self.kf.predict(m, c)
            c_adj = c + self.q_scales[j] * (c_pred - c)
            c_adj = 0.5 * (c_adj + c_adj.T) + self.eye8
            self.means[j] = m_pred
            self.covs[j] = c_adj

        self.mu = c_bar / np.sum(c_bar)
        return self._fuse()

    def update(self, measurement):
        z = np.asarray(measurement, dtype=np.float64)
        log_liks = np.zeros(3, dtype=np.float64)
        new_means, new_covs = [], []
        for j in range(3):
            pm, pc = self.kf.project(self.means[j], self.covs[j])
            pc = 0.5 * (pc + pc.T) + np.eye(4, dtype=np.float64) * 1e-4
            innov = z - pm
            try:
                inv_s = np.linalg.inv(pc)
                maha = float(innov @ inv_s @ innov)
                # Remove logdet bias that unfairly favored tight CP covariance
                log_liks[j] = -0.5 * maha
            except np.linalg.LinAlgError:
                log_liks[j] = -10.0
            um, uc = self.kf.update(self.means[j], self.covs[j], z)
            uc = 0.5 * (uc + uc.T) + self.eye8
            new_means.append(um)
            new_covs.append(uc)

        # Gentle speed-consistency prior using CV mode speed estimate
        cv_m = new_means[1]
        h = max(10.0, float(cv_m[3]))
        speed_norm = float(np.linalg.norm(cv_m[4:6])) / h
        thresh = 0.010 * self.scale
        prior_w = np.array([1.2, 1.0, 0.7] if speed_norm < thresh else [0.15, 1.35, 0.90], dtype=np.float64)

        logits = log_liks - np.max(log_liks)
        lik = np.exp(np.clip(logits, -30.0, 0.0))
        mu_new = self.mu * prior_w * lik
        if mu_new.sum() <= 1e-12:
            mu_new = self.mu.copy()
        mu_new = np.maximum(mu_new / mu_new.sum(), 1e-3)
        self.mu = mu_new / mu_new.sum()
        self.means = new_means
        self.covs = new_covs
        return self._fuse()


class FinalProp1Tracker(MotionV2Tracker):
    """Clean finalist tracker for B1_CMC, P1_A_lost_vh, P1_B_lost_vh_foot, P1_C_imm_v2."""

    def __init__(self, cfg, variant="P1_A_lost_vh", fps=30.0):
        use_motion = variant in ("P1_A_lost_vh", "P1_B_lost_vh_foot")
        super().__init__(
            cfg,
            mode="p1_v2_cmc" if use_motion else "b1_cmc",
            fps=fps,
            use_cmc=True,
            cap_h=0.06,
            gain=0.8,
            stop_damp=0.15,
            decel_damp=0.80,
            turn_rot=0.0,
            max_gap=3,
        )
        self.variant = variant
        self.base_weight = float(cfg["weight"])
        self.foot_anchor = variant == "P1_B_lost_vh_foot"
        self.lost_coast_vh = variant in ("P1_A_lost_vh", "P1_B_lost_vh_foot", "P1_C_imm_v2")
        self.use_imm = variant == "P1_C_imm_v2"
        self.imm_map = {}

    def _pre_first_associate(self, strack_pool, unconfirmed, img, results_high):
        if self.use_cmc and self.current_warp is not None:
            multi_gmc_xyah(strack_pool, self.current_warp)
            multi_gmc_xyah(unconfirmed, self.current_warp)
            for hist in self.history.values():
                hist.warp(self.current_warp)
            if self.use_imm:
                for imm in self.imm_map.values():
                    imm.warp(self.current_warp)

        if self.use_imm:
            for tr in strack_pool:
                imm = self.imm_map.get(tr.track_id)
                if imm is not None:
                    tr.mean, tr.covariance = imm.predict()

        if self.lost_coast_vh:
            for tr in self.lost_stracks:
                tr.mean[6] *= 0.30
                tr.mean[7] *= 0.30
                hist = self.history.get(tr.track_id)
                if hist is not None:
                    if hist.state == "stop":
                        tr.mean[4:6] *= self.stop_damp
                    elif hist.state == "decel":
                        tr.mean[4:6] *= self.decel_damp

    def first_costs(self, strack_pool, detections):
        if self.variant in ("P1_A_lost_vh", "P1_B_lost_vh_foot"):
            return super().first_costs(strack_pool, detections)
        # B1_CMC and P1_C_imm_v2 use standard ReIDTracker first_costs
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
                    app = (1.0 - np.clip(feats[valid] @ old, -1.0, 1.0)) / 2.0
                    costs[i, valid] = association_cost(
                        costs[i, valid], app, self.base_weight, self.policy_name, self.args.match_thresh
                    )
        return costs

    def update(self, boxes, image):
        output = super(MotionV2Tracker, self).update(boxes, image)
        live = {t.track_id for t in self.tracked_stracks + self.lost_stracks}
        for track in self.tracked_stracks:
            if track.frame_id != self.frame_id:
                continue
            x, y, w, h = track.tlwh
            tid = track.track_id
            if self.variant in ("P1_A_lost_vh", "P1_B_lost_vh_foot"):
                if tid not in self.history:
                    self.history[tid] = MotionV3(self.fps, max_gap=self.max_gap, foot_anchor=self.foot_anchor)
                anchor = (x + 0.5 * w, y + h) if self.foot_anchor else (x + 0.5 * w, y + 0.5 * h)
                self.history[tid].observe(self.frame_id, anchor, h)
                if self.history[tid].state == "stop":
                    track.mean[4:6] *= self.stop_damp
            if self.use_imm:
                meas = track.convert_coords(track.tlwh)
                if tid not in self.imm_map:
                    self.imm_map[tid] = IMMFilterV2(track.mean, track.covariance, track.kalman_filter, fps=self.fps)
                else:
                    track.mean, track.covariance = self.imm_map[tid].update(meas)
        self.history = {k: v for k, v in self.history.items() if k in live}
        self.imm_map = {k: v for k, v in self.imm_map.items() if k in live}
        return output


def load_m1280_test_seq(split, name, n):
    with np.load(ROOT / f"runs/exp_h/test_cache_m_1280/{name}.npz", allow_pickle=False) as z:
        b, f, o = z["boxes"], z["vectors"], z["offsets"]
    warps = np.load(ROOT / f"runs/exp_h/test_warps_m_1280_d4/{name}.npy")
    for i in range(n):
        yield i, b[o[i]:o[i + 1]], f[o[i]:o[i + 1]], warps[i]


def load_mot20_m960_seq(split, name, n):
    warps = np.load(ROOT / f"runs/exp_e/warps/MOT20_d4/{name}.npy")
    for lo in range(0, n, CHUNK):
        cnt = min(CHUNK, n - lo)
        b, f, o = load_chunk(ROOT / f"runs/exp_e/cache/MOT20/960/{name}_{lo + 1:06}.npz", cnt)
        for j in range(cnt):
            idx = lo + j
            yield idx, b[o[j]:o[j + 1]], f[o[j]:o[j + 1]], warps[idx]


def eval_bench(bench_name, dataset, split, seq_specs, loader_fn, base_cfg, variant, stride=1):
    work = RUNS / "eval" / bench_name / variant
    arm_cache = work / "arm_rows.json"
    if arm_cache.exists():
        return json.loads(arm_cache.read_text())

    gt_base = ROOT / (
        "runs/b0/tune/all" if (dataset == "MOT17" and split == "tune")
        else "runs/b0/test/all" if dataset == "MOT17"
        else "runs/mot20"
    )
    lengths = {}
    for name, n in seq_specs:
        lengths[name] = len(range(0, n, stride))
        gt_dest = work / f"gt/{name}/gt/gt.txt"
        gt_dest.parent.mkdir(parents=True, exist_ok=True)
        if stride == 1:
            shutil.copyfile(gt_base / f"gt/{name}/gt/gt.txt", gt_dest)
        else:
            raw = np.loadtxt(gt_base / f"gt/{name}/gt/gt.txt", delimiter=",", ndmin=2)
            kept = raw[(raw[:, 0].astype(int) - 1) % stride == 0].copy()
            kept[:, 0] = (kept[:, 0].astype(int) - 1) // stride + 1
            np.savetxt(gt_dest, kept, delimiter=",", fmt=["%d", "%d", "%.2f", "%.2f", "%.2f", "%.2f", "%d", "%d", "%.6f"])

    for name, n in seq_specs:
        fps = seq_fps_any(dataset, name) / stride
        tracker = FinalProp1Tracker(base_cfg, variant=variant, fps=fps)
        dest = work / f"trackers/P1/data/{name}.txt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        composed_warp = None
        out_f = 0
        with dest.open("w") as stream:
            for idx, det, feat, warp in loader_fn(split, name, n):
                if stride > 1:
                    if composed_warp is None:
                        composed_warp = warp.copy()
                    else:
                        A1, t1 = warp[:2, :2], warp[:2, 2]
                        A0, t0 = composed_warp[:2, :2], composed_warp[:2, 2]
                        composed_warp = np.hstack([A1 @ A0, (A1 @ t0 + t1)[:, None]]).astype(np.float32)
                    if idx % stride != 0:
                        continue
                    use_warp = composed_warp
                    composed_warp = None
                else:
                    use_warp = warp
                out_f += 1
                tracker.features = feat
                tracker.current_warp = use_warp
                for x, y, r, b, tid, score, *_ in tracker.update(Boxes(det, (1, 1)), None):
                    stream.write(f"{out_f},{int(tid)},{x:.4f},{y:.4f},{r - x:.4f},{b - y:.4f},{score:.6f},-1,-1,-1\n")

    rows = evaluate_rich(work, lengths, "P1", benchmark=dataset)
    comb = dict(benchmark=bench_name, dataset=dataset, split=split, variant=variant, **rows[-1])
    arm_cache.write_text(json.dumps(comb, indent=2), encoding="utf-8")
    print(
        f"[{bench_name:14s}] {variant:18s} | HOTA={comb['HOTA']:6.2f} AssA={comb['AssA']:6.2f} "
        f"IDF1={comb['IDF1']:6.2f} MOTA={comb['MOTA']:6.2f} IDSW={comb['IDSW']:5d}",
        flush=True,
    )
    return comb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw_cfg = json.loads((ROOT / "results/association/test_inputs.json").read_text())
    assoc_lock = json.loads((ROOT / "results/association/locked.json").read_text())
    exp_c = json.loads((ROOT / "results/exp_c/locked.json").read_text())
    p3 = exp_c["P3_fastcond"]

    cfg_old = copy.deepcopy(raw_cfg)
    cfg_old["weight"] = assoc_lock["weight"]  # 0.25
    cfg_old["policy"] = assoc_lock["policy"]

    cfg_m = copy.deepcopy(raw_cfg)
    cfg_m["tracker"]["track_high_thresh"] = p3["track_high_thresh"]  # 0.45
    cfg_m["tracker"]["new_track_thresh"] = p3["new_track_thresh"]
    cfg_m["weight"] = p3["weight"]  # 0.15
    cfg_m["policy"] = assoc_lock["policy"]

    cfg_m20 = copy.deepcopy(raw_cfg)
    cfg_m20["tracker"]["track_high_thresh"] = 0.25
    cfg_m20["tracker"]["new_track_thresh"] = 0.25
    cfg_m20["weight"] = 0.25
    cfg_m20["policy"] = assoc_lock["policy"]

    tune_specs = [(n, l) for n, l, _ in windows("tune")]
    test_specs = [(n, l) for n, l, _, _ in sequences("MOT17")]
    m20_specs = [(n, l) for n, l, _, _ in sequences("MOT20")]

    variants = ("B1_CMC", "P1_A_lost_vh", "P1_B_lost_vh_foot", "P1_C_imm_v2")
    all_rows = []

    benchmarks = [
        ("tune_old640", "MOT17", "tune", tune_specs, load_old640_seq, cfg_old, 1),
        ("tune_m960", "MOT17", "tune", tune_specs, load_m960_seq, cfg_m, 1),
        ("old640_test", "MOT17", "test", test_specs, load_old640_seq, cfg_old, 1),
        ("m960_test", "MOT17", "test", test_specs, load_m960_seq, cfg_m, 1),
        ("m960_15fps", "MOT17", "test", test_specs, load_m960_seq, cfg_m, 2),
        ("m1280_test", "MOT17", "test", test_specs, load_m1280_test_seq, cfg_m, 1),
        ("mot20_m960", "MOT20", "all", m20_specs, load_mot20_m960_seq, cfg_m20, 1),
    ]

    for bname, ds, sp, specs, lfn, bcfg, stride in benchmarks:
        for v in variants:
            all_rows.append(eval_bench(bname, ds, sp, specs, lfn, bcfg, v, stride=stride))

    write(OUT / "comparison.csv", all_rows)

    # Stability & final winner selection across the 5 test benchmarks
    test_bnames = ("old640_test", "m960_test", "m960_15fps", "m1280_test", "mot20_m960")
    by_bv = {(r["benchmark"], r["variant"]): r for r in all_rows}
    scorecard = {}
    for v in ("P1_A_lost_vh", "P1_B_lost_vh_foot", "P1_C_imm_v2"):
        dh = [round(by_bv[(b, v)]["HOTA"] - by_bv[(b, "B1_CMC")]["HOTA"], 4) for b in test_bnames]
        da = [round(by_bv[(b, v)]["AssA"] - by_bv[(b, "B1_CMC")]["AssA"], 4) for b in test_bnames]
        di = [round(by_bv[(b, v)]["IDF1"] - by_bv[(b, "B1_CMC")]["IDF1"], 4) for b in test_bnames]
        didsw = [by_bv[(b, v)]["IDSW"] - by_bv[(b, "B1_CMC")]["IDSW"] for b in test_bnames]
        scorecard[v] = {
            "delta_hota_by_bench": dict(zip(test_bnames, dh)),
            "delta_assa_by_bench": dict(zip(test_bnames, da)),
            "delta_idf1_by_bench": dict(zip(test_bnames, di)),
            "delta_idsw_by_bench": dict(zip(test_bnames, didsw)),
            "mean_delta_hota": round(float(np.mean(dh)), 4),
            "min_delta_hota": round(float(np.min(dh)), 4),
            "wins_vs_b1": int(sum(d >= 0 for d in dh)),
            "mean_delta_assa": round(float(np.mean(da)), 4),
            "mean_delta_idf1": round(float(np.mean(di)), 4),
        }

    # Winner: maximize (# of non-negative benchmarks, min_delta_hota, mean_delta_hota, mean_delta_assa)
    winner = max(
        scorecard.keys(),
        key=lambda v: (
            scorecard[v]["wins_vs_b1"],
            scorecard[v]["min_delta_hota"] >= -0.05,
            scorecard[v]["mean_delta_hota"],
            scorecard[v]["mean_delta_assa"],
        ),
    )

    locked_final = {
        "locked_variant": winner,
        "scorecard": scorecard,
        "benchmarks": list(test_bnames),
    }
    (OUT / "LOCKED_FINAL.json").write_text(json.dumps(locked_final, indent=2), encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps({"locked_final": locked_final, "rows": all_rows}, indent=2), encoding="utf-8")
    print("\n=== FINAL SCORECARD ===")
    print(json.dumps(locked_final, indent=2), flush=True)


if __name__ == "__main__":
    main()
