"""Exp P1-v3: Ablate all 5 PROP 1 enhancement directions on BOTH old640 and YOLO11m 960.
  #1 lost_coast_vh  : Lost-track multi-frame state coasting + vh/va damping
  #2 state_fusion   : Motion-state-aware spatial vs appearance fusion weight
  #3 adapt_q        : State-adaptive Kalman covariance Q + turn/accel IoU gate relaxation
  #4 use_imm        : 3-model Interacting Multiple Model (CP / CV / Maneuver) in XYAH
  #5 foot_anchor    : Foot-center (cx, y2) observation anchor + height-jump guard

Strict zero-leakage protocol:
  - Never modifies motion.py, run_p1.py, or exp_p1_v2.py.
  - Locks parameters strictly on MOT17 tune (532 frames).
  - Evaluates locked variants on MOT17 test (2,659 frames) and 15 FPS stress test.
"""
import copy
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from ultralytics.trackers.utils import matching
from ultralytics.trackers.utils.kalman_filter import KalmanFilterXYAH

from detector_modes import sequences
from detector_strengthening import windows
from exp_d_cmc import multi_gmc_xyah
from exp_p1_v2 import (
    MOVING_SEQS,
    STATIC_SEQS,
    MotionV2,
    MotionV2Tracker,
    evaluate_rich,
    load_m960_seq,
    load_old640_seq,
    seq_fps,
)
from optimize import write
from run_b1 import ROOT, Boxes, association_cost

RUNS = ROOT / "runs/exp_p1_v3"
OUT = ROOT / "results/exp_p1_v3"


class MotionV3(MotionV2):
    """MotionV2 with optional foot-anchor (cx, y2) and height-jump guard."""

    def __init__(self, fps=30.0, max_gap=3, foot_anchor=False, h_jump_tol=0.20):
        super().__init__(fps=fps, max_gap=max_gap)
        self.foot_anchor = bool(foot_anchor)
        self.h_jump_tol = float(h_jump_tol)
        self.prev_h = None

    def observe(self, frame, center, height):
        if self.prev_h is not None and abs(height - self.prev_h) / max(1.0, self.prev_h) > self.h_jump_tol:
            # Occlusion box-shrink/grow jump: hold previous state & skip velocity update
            self.frame = frame
            self.prev_h = float(height)
            return
        self.prev_h = float(height)
        super().observe(frame, center, height)


class IMMFilterXYAH:
    """3-mode Interacting Multiple Model filter in XYAH space:
      Mode 0: CP / Stop (velocity damped, tight Q)
      Mode 1: CV / Move (standard ByteTrack KalmanFilterXYAH)
      Mode 2: Maneuver (expanded Q for turns / acceleration)
    """

    def __init__(self, mean, cov, kf: KalmanFilterXYAH):
        self.kf = kf
        self.means = [mean.astype(np.float64).copy() for _ in range(3)]
        self.covs = [cov.astype(np.float64).copy() for _ in range(3)]
        self.mu = np.array([0.20, 0.60, 0.20], dtype=np.float64)
        self.Pi = np.array([
            [0.85, 0.075, 0.075],
            [0.075, 0.85, 0.075],
            [0.075, 0.075, 0.85],
        ], dtype=np.float64)
        self.q_scales = (0.4, 1.0, 2.5)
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
        # 1. Interaction / mixing
        c_bar = self.Pi.T @ self.mu
        c_bar = np.maximum(c_bar, 1e-9)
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

        # 2. Mode-conditional prediction
        for j in range(3):
            m = mix_means[j].copy()
            c = mix_covs[j].copy()
            if j == 0:
                m[4:6] *= 0.15
                m[6:8] *= 0.30
            m_pred, c_pred = self.kf.predict(m, c)
            # Scale process noise diff around predicted cov safely
            diff = c_pred - c
            c_adj = c + self.q_scales[j] * diff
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
                sign, logdet = np.linalg.slogdet(pc)
                if sign <= 0:
                    raise np.linalg.LinAlgError("non-pd")
                maha = float(innov @ inv_s @ innov)
                log_liks[j] = -0.5 * (maha + logdet)
            except np.linalg.LinAlgError:
                log_liks[j] = -10.0
            um, uc = self.kf.update(self.means[j], self.covs[j], z)
            uc = 0.5 * (uc + uc.T) + self.eye8
            new_means.append(um)
            new_covs.append(uc)

        # Stable softmax posterior update with floor
        logits = log_liks - np.max(log_liks)
        lik = np.exp(np.clip(logits, -30.0, 0.0))
        mu_new = self.mu * lik
        if mu_new.sum() <= 1e-12:
            mu_new = self.mu.copy()
        mu_new = np.maximum(mu_new / mu_new.sum(), 1e-3)
        self.mu = mu_new / mu_new.sum()
        self.means = new_means
        self.covs = new_covs
        return self._fuse()


class Prop1V3Tracker(MotionV2Tracker):
    """Modular PROP 1 v3 tracker supporting independent toggles for #1-#5."""

    def __init__(
        self,
        cfg,
        mode="p1_v3",
        fps=30.0,
        use_cmc=True,
        lost_coast_vh=False,
        state_fusion=None,  # (w_stable, w_maneuver)
        adapt_q=False,
        use_imm=False,
        foot_anchor=False,
        use_v2_offset=True,
        cap_h=0.06,
        gain=0.8,
        stop_damp=0.15,
        decel_damp=0.80,
        turn_rot=0.0,
        max_gap=3,
    ):
        super().__init__(
            cfg,
            mode="p1_v2_cmc" if (use_v2_offset or lost_coast_vh or state_fusion or adapt_q or foot_anchor or use_imm) else mode,
            fps=fps,
            use_cmc=use_cmc,
            cap_h=cap_h,
            gain=gain,
            stop_damp=stop_damp,
            decel_damp=decel_damp,
            turn_rot=turn_rot,
            max_gap=max_gap,
        )
        self.base_weight = float(cfg["weight"])
        self.lost_coast_vh = bool(lost_coast_vh)
        self.state_fusion = state_fusion
        self.adapt_q = bool(adapt_q)
        self.use_imm = bool(use_imm)
        self.foot_anchor = bool(foot_anchor)
        self.use_v2_offset = bool(use_v2_offset)
        self.imm_map = {}  # tid -> IMMFilterXYAH

    def _pre_first_associate(self, strack_pool, unconfirmed, img, results_high):
        if self.use_cmc and self.current_warp is not None:
            multi_gmc_xyah(strack_pool, self.current_warp)
            multi_gmc_xyah(unconfirmed, self.current_warp)
            for hist in self.history.values():
                hist.warp(self.current_warp)
            if self.use_imm:
                for imm in self.imm_map.values():
                    imm.warp(self.current_warp)

        # #4 IMM prediction replaces predicted mean/cov before association
        if self.use_imm:
            for tr in strack_pool:
                imm = self.imm_map.get(tr.track_id)
                if imm is not None:
                    tr.mean, tr.covariance = imm.predict()

        # #1 Lost-track multi-frame state coasting + vh/va damping
        if self.lost_coast_vh:
            for tr in self.lost_stracks:
                tr.mean[6] *= 0.30
                tr.mean[7] *= 0.30
                hist = self.history.get(tr.track_id)
                if hist is not None:
                    if hist.state == "stop":
                        tr.mean[4:6] *= self.stop_damp
                        self.counts["lost_stop_damp"] += 1
                    elif hist.state == "decel":
                        tr.mean[4:6] *= self.decel_damp
                        self.counts["lost_decel_damp"] += 1

        # #3 State-adaptive Kalman covariance Q
        if self.adapt_q:
            for tr in strack_pool:
                hist = self.history.get(tr.track_id)
                if hist is not None and (self.frame_id - hist.frame) <= self.max_gap:
                    if hist.state == "stop":
                        tr.covariance[:2, :2] *= 0.7
                        self.counts["q_tight"] += 1
                    elif hist.state in ("turn", "accel"):
                        tr.covariance[:2, :2] *= 1.8
                        self.counts["q_expand"] += 1

    def first_costs(self, strack_pool, detections):
        predicted = []
        lost_ids = {t.track_id for t in self.lost_stracks}
        for track in strack_pool:
            hist = self.history.get(track.track_id)
            if hist is not None:
                self.counts[hist.state] += 1
                if self.use_v2_offset and hist.state not in ("warmup", "move") and (self.frame_id - hist.frame) <= self.max_gap:
                    track = copy.copy(track)
                    track.mean = track.mean.copy()
                    if hist.state == "stop":
                        track.mean[4:6] *= self.stop_damp
                    elif hist.state == "decel" and track.track_id in lost_ids:
                        track.mean[4:6] *= self.decel_damp
                    off = hist.offset(
                        self.frame_id, track.mean[4:6],
                        cap_h=self.cap_h, gain=self.gain,
                        turn_rot=self.turn_rot, max_age=self.max_gap,
                    )
                    if np.any(off != 0):
                        track.mean[:2] += off
                        self.counts["offset_applied"] += 1
            predicted.append(track)

        # Compute base costs via BYTETracker (IoU)
        costs = self.get_dists(predicted, detections)
        if predicted and detections:
            spatial = matching.iou_distance(predicted, detections)
            feats = self.features[[d.idx for d in detections]]
            has_feat = np.any(feats, axis=1)
            for i, track in enumerate(predicted):
                tid = track.track_id
                old = self.memory.get(tid)
                w = self.base_weight
                if self.state_fusion is not None:
                    w_stable, w_man = self.state_fusion
                    if self.use_imm and tid in self.imm_map:
                        mu = self.imm_map[tid].mu
                        w = float(w_stable * (mu[0] + mu[1]) + w_man * mu[2])
                    else:
                        hist = self.history.get(tid)
                        if tid in lost_ids or (hist is not None and hist.state in ("turn", "accel", "decel")):
                            w = float(w_man)
                        else:
                            w = float(w_stable)
                if old is not None and w > 0.0:
                    valid = (spatial[i] <= 0.9) & has_feat
                    if np.any(valid):
                        appearance = (1.0 - np.clip(feats[valid] @ old, -1.0, 1.0)) / 2.0
                        costs[i, valid] = association_cost(
                            costs[i, valid], appearance, w, self.policy_name, self.args.match_thresh
                        )
                        # #3 small turn/accel IoU gate relaxation when appearance agrees
                        if self.adapt_q:
                            hist = self.history.get(tid)
                            if hist is not None and hist.state in ("turn", "accel"):
                                good_app = appearance < 0.20
                                if np.any(good_app):
                                    v_idx = np.flatnonzero(valid)[good_app]
                                    costs[i, v_idx] -= 0.03
        return costs

    def update(self, boxes, image):
        output = super(MotionV2Tracker, self).update(boxes, image)
        live = {t.track_id for t in self.tracked_stracks + self.lost_stracks}
        for track in self.tracked_stracks:
            if track.frame_id != self.frame_id:
                continue
            x, y, w, h = track.tlwh
            tid = track.track_id
            if tid not in self.history:
                self.history[tid] = MotionV3(self.fps, max_gap=self.max_gap, foot_anchor=self.foot_anchor)
            anchor = (x + 0.5 * w, y + h) if self.foot_anchor else (x + 0.5 * w, y + 0.5 * h)
            self.history[tid].observe(self.frame_id, anchor, h)
            if self.use_v2_offset and self.history[tid].state == "stop":
                track.mean[4:6] *= self.stop_damp
            if self.use_imm:
                meas = track.convert_coords(track.tlwh)
                if tid not in self.imm_map:
                    self.imm_map[tid] = IMMFilterXYAH(track.mean, track.covariance, track.kalman_filter)
                else:
                    track.mean, track.covariance = self.imm_map[tid].update(meas)
        self.history = {k: v for k, v in self.history.items() if k in live}
        self.imm_map = {k: v for k, v in self.imm_map.items() if k in live}
        return output


def run_variant(det_name, split, seq_specs, loader_fn, base_cfg, tag, kw, stride=1):
    work = RUNS / "eval" / det_name / split / f"s{stride}_{tag}"
    arm_cache = work / "arm_rows.json"
    if arm_cache.exists():
        return json.loads(arm_cache.read_text())

    gt_base = ROOT / ("runs/b0/tune/all" if split == "tune" else "runs/b0/test/all")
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

    counts = Counter()
    for name, n in seq_specs:
        fps = seq_fps(name) / stride
        tracker = Prop1V3Tracker(base_cfg, fps=fps, use_cmc=True, **kw)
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
        counts.update(tracker.counts)

    rows = evaluate_rich(work, lengths, "P1", benchmark="MOT17")
    s_rows = [r for r in rows if r["sequence"] in STATIC_SEQS]
    m_rows = [r for r in rows if r["sequence"] in MOVING_SEQS]
    s_hota = round(float(np.average([r["HOTA"] for r in s_rows], weights=[r["frames"] for r in s_rows])), 4)
    m_hota = round(float(np.average([r["HOTA"] for r in m_rows], weights=[r["frames"] for r in m_rows])), 4)
    out_rows = [
        dict(detector=det_name, split=split, stride=stride, variant=tag,
             static_hota=s_hota if r["sequence"] == "COMBINED_SEQ" else "",
             moving_hota=m_hota if r["sequence"] == "COMBINED_SEQ" else "",
             **r)
        for r in rows
    ]
    arm_cache.write_text(json.dumps(out_rows, indent=2), encoding="utf-8")
    c = [r for r in out_rows if r["sequence"] == "COMBINED_SEQ"][0]
    print(f"[{det_name:6s}/{split:4s}/s{stride}] {tag:22s} | HOTA={c['HOTA']:6.2f} AssA={c['AssA']:6.2f} IDF1={c['IDF1']:6.2f} MOTA={c['MOTA']:6.2f} IDSW={c['IDSW']:4d} | stat={s_hota:5.2f} mov={m_hota:5.2f}", flush=True)
    return out_rows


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
    cfg_m["tracker"]["track_high_thresh"] = p3["track_high_thresh"]
    cfg_m["tracker"]["new_track_thresh"] = p3["new_track_thresh"]
    cfg_m["weight"] = p3["weight"]  # 0.15
    cfg_m["policy"] = assoc_lock["policy"]

    tune_specs = [(n, l) for n, l, _ in windows("tune")]
    test_specs = [(n, l) for n, l, _, _ in sequences("MOT17")]

    tune_rows = []
    test_rows = []
    locked_info = {}

    for det_name, loader_fn, base_cfg, fusion_pairs in (
        ("old640", load_old640_seq, cfg_old, ((0.20, 0.35), (0.15, 0.40))),
        ("m960", load_m960_seq, cfg_m, ((0.10, 0.25), (0.10, 0.35))),
    ):
        # Tune ablations (strictly on MOT17 tune)
        t_b1 = run_variant(det_name, "tune", tune_specs, loader_fn, base_cfg, "B1_CMC", {"mode": "b1_cmc", "use_v2_offset": False})[-1]
        t_p1v2 = run_variant(det_name, "tune", tune_specs, loader_fn, base_cfg, "P1_v2_CMC", {"use_v2_offset": True})[-1]
        t_1 = run_variant(det_name, "tune", tune_specs, loader_fn, base_cfg, "v3_1_lost_vh", {"use_v2_offset": True, "lost_coast_vh": True})[-1]

        t_2s = []
        for fp in fusion_pairs:
            r = run_variant(det_name, "tune", tune_specs, loader_fn, base_cfg, f"v3_2_fus_{fp[0]}_{fp[1]}", {"use_v2_offset": True, "state_fusion": fp})[-1]
            t_2s.append((fp, r))
        best_fp, t_2 = max(t_2s, key=lambda x: (x[1]["HOTA"], x[1]["AssA"], x[1]["IDF1"]))

        t_3 = run_variant(det_name, "tune", tune_specs, loader_fn, base_cfg, "v3_3_adapt_q", {"use_v2_offset": True, "adapt_q": True})[-1]
        t_4 = run_variant(det_name, "tune", tune_specs, loader_fn, base_cfg, "v3_4_imm", {"use_v2_offset": False, "use_imm": True})[-1]
        t_5 = run_variant(det_name, "tune", tune_specs, loader_fn, base_cfg, "v3_5_foot_anchor", {"use_v2_offset": True, "foot_anchor": True})[-1]

        combo_kw = {"use_v2_offset": True}
        if t_1["HOTA"] >= t_p1v2["HOTA"]:
            combo_kw["lost_coast_vh"] = True
        if t_2["HOTA"] >= t_p1v2["HOTA"]:
            combo_kw["state_fusion"] = best_fp
        if t_3["HOTA"] >= t_p1v2["HOTA"]:
            combo_kw["adapt_q"] = True
        if t_5["HOTA"] >= t_p1v2["HOTA"]:
            combo_kw["foot_anchor"] = True

        t_combo = run_variant(det_name, "tune", tune_specs, loader_fn, base_cfg, "v3_combo_rules", combo_kw)[-1]
        imm_fus_kw = {"use_v2_offset": False, "use_imm": True, "state_fusion": best_fp, "lost_coast_vh": True}
        t_imm_fus = run_variant(det_name, "tune", tune_specs, loader_fn, base_cfg, "v3_imm_fusion", imm_fus_kw)[-1]

        tune_rows.extend([t_b1, t_p1v2, t_1, *[r for _, r in t_2s], t_3, t_4, t_5, t_combo, t_imm_fus])
        locked_info[det_name] = {"best_fusion_pair": list(best_fp), "combo_rules_kwargs": combo_kw, "imm_fusion_kwargs": imm_fus_kw}
        print(f"LOCKED {det_name}: fusion={best_fp} combo={combo_kw}", flush=True)

        # Full test ablation (single pass)
        for tag, kw in (
            ("B1_CMC", {"mode": "b1_cmc", "use_v2_offset": False}),
            ("P1_v2_CMC", {"use_v2_offset": True}),
            ("v3_1_lost_vh", {"use_v2_offset": True, "lost_coast_vh": True}),
            ("v3_2_state_fusion", {"use_v2_offset": True, "state_fusion": best_fp}),
            ("v3_3_adapt_q", {"use_v2_offset": True, "adapt_q": True}),
            ("v3_4_imm", {"use_v2_offset": False, "use_imm": True}),
            ("v3_5_foot_anchor", {"use_v2_offset": True, "foot_anchor": True}),
            ("v3_combo_rules", combo_kw),
            ("v3_imm_fusion", imm_fus_kw),
        ):
            res = run_variant(det_name, "test", test_specs, loader_fn, base_cfg, tag, kw)
            test_rows.extend(res)

        if det_name == "m960":
            for tag, kw in (
                ("B1_CMC", {"mode": "b1_cmc", "use_v2_offset": False}),
                ("P1_v2_CMC", {"use_v2_offset": True}),
                ("v3_combo_rules", combo_kw),
                ("v3_4_imm", {"use_v2_offset": False, "use_imm": True}),
                ("v3_imm_fusion", imm_fus_kw),
            ):
                res = run_variant(det_name, "test", test_specs, loader_fn, base_cfg, tag, kw, stride=2)
                test_rows.extend(res)

    combined_test = [r for r in test_rows if r["sequence"] == "COMBINED_SEQ"]
    write(OUT / "tune.csv", tune_rows)
    write(OUT / "test_combined.csv", combined_test)
    write(OUT / "test_all_sequences.csv", test_rows)
    (OUT / "summary.json").write_text(json.dumps({"locked": locked_info, "tune": tune_rows, "test_combined": combined_test}, indent=2), encoding="utf-8")
    print(f"Saved {OUT / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
