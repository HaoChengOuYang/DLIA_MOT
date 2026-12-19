"""Exp P1-v2: Upgraded Motion-State-Aware Prediction (PROP 1 v2) with full ablation
on BOTH the old 640 detector (runs/b0+b1) and the new ch_mot17_yolo11m_960 detector.

Zero-leakage protocol:
  - Never modifies motion.py or run_p1.py (parity untouched).
  - Tunes MotionV2 hyperparameters strictly on MOT17 tune (532 frames).
  - Evaluates locked configs on MOT17 test (2,659 frames), Static vs Moving cameras,
    and a 15 FPS (2x frame-skip) stress test on the 11m detector.
"""
import configparser
import copy
import csv
import json
import shutil
from collections import Counter, deque
from pathlib import Path

import numpy as np
import trackeval
from ultralytics.trackers.utils import matching

from detector_modes import CHUNK, load_chunk, sequences
from detector_strengthening import windows
from exp_d_cmc import multi_gmc_xyah
from optimize import write
from run_b1 import ROOT, Boxes, ReIDTracker

RUNS = ROOT / "runs/exp_p1_v2"
OUT = ROOT / "results/exp_p1_v2"
STATIC_SEQS = {"MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-09-FRCNN"}
MOVING_SEQS = {"MOT17-05-FRCNN", "MOT17-10-FRCNN", "MOT17-11-FRCNN", "MOT17-13-FRCNN"}


def seq_fps(name):
    cfg = configparser.ConfigParser()
    cfg.read(ROOT / "data/raw/MOT17/train" / name / "seqinfo.ini")
    return cfg["Sequence"].getfloat("frameRate")


def rotate_vec(v, theta):
    c, s = float(np.cos(theta)), float(np.sin(theta))
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]], dtype=np.float32)


class MotionV2:
    """CMC-compensated, fps-scaled, short-gap-tolerant causal motion state estimator."""

    def __init__(self, fps=30.0, max_gap=3):
        self.scale = 30.0 / max(1.0, float(fps))
        self.max_gap = int(max_gap)
        self.samples = deque(maxlen=9)  # (frame, cx, cy, h)
        self.previous = self.state = "warmup"
        self.frame = None
        self.height = 100.0
        self.velocity = np.zeros(2, dtype=np.float32)
        self.acceleration = np.zeros(2, dtype=np.float32)
        self.delta_theta = 0.0

    def warp(self, H):
        """Transform stored coordinates and velocities into the next frame via CMC affine 2x3."""
        A, t = H[:2, :2].astype(np.float32), H[:2, 2].astype(np.float32)
        s = max(1e-6, float(np.linalg.norm(A[:, 0])))
        self.samples = deque(
            [(f, float(A[0, 0] * x + A[0, 1] * y + t[0]),
              float(A[1, 0] * x + A[1, 1] * y + t[1]), float(h * s))
             for f, x, y, h in self.samples],
            maxlen=self.samples.maxlen,
        )
        self.velocity = (A @ self.velocity).astype(np.float32)
        self.acceleration = (A @ self.acceleration).astype(np.float32)
        self.height *= s

    def observe(self, frame, center, height):
        if self.frame is not None and (frame - self.frame) > self.max_gap:
            self.samples.clear()
            self.previous = self.state = "warmup"
            self.delta_theta = 0.0
        self.frame = frame
        self.samples.append((int(frame), float(center[0]), float(center[1]), float(height)))
        if len(self.samples) < 5:
            return
        data = np.array(self.samples, dtype=np.float64)
        self.height = max(1.0, float(np.median(data[:, 3])))
        # Split into two adjacent temporal windows (dt-normalized per frame)
        mid = len(data) // 2
        f0, p0 = data[0, 0], data[0, 1:3]
        fm, pm = data[mid, 0], data[mid, 1:3]
        f1, p1 = data[-1, 0], data[-1, 1:3]
        dt1 = max(1.0, fm - f0)
        dt2 = max(1.0, f1 - fm)
        before = (pm - p0) / dt1
        vel = (p1 - pm) / dt2
        self.velocity = vel.astype(np.float32)
        self.acceleration = ((vel - before) / (0.5 * (dt1 + dt2))).astype(np.float32)

        u = float(np.linalg.norm(before)) / self.height
        v = float(np.linalg.norm(vel)) / self.height
        k = self.scale

        if u > 0.005 * k and v > 0.005 * k:
            a1 = np.arctan2(before[1], before[0])
            a2 = np.arctan2(vel[1], vel[0])
            dth = (a2 - a1 + np.pi) % (2.0 * np.pi) - np.pi
            self.delta_theta = float(dth / (0.5 * (dt1 + dt2)))
        else:
            self.delta_theta = 0.0

        if v < 0.005 * k:
            candidate = "stop"
        elif u > 0.007 * k and v > 0.007 * k and float(before @ vel) < 0.819152 * u * v * (self.height ** 2):
            candidate = "turn"
        elif v - u > max(0.004 * k, 0.25 * u):
            candidate = "accel"
        elif u - v > max(0.004 * k, 0.25 * u):
            candidate = "decel"
        else:
            candidate = "move"

        if candidate == self.previous:
            self.state = candidate
        elif self.state == "warmup" or candidate != self.state:
            self.state = "move"
        self.previous = candidate

    def offset(self, frame, kf_velocity, cap_h=0.08, gain=0.8, turn_rot=0.5, max_age=3):
        if self.frame is None or (frame - self.frame) > max_age or self.state in ("warmup", "move"):
            return np.zeros(2, dtype=np.float32)
        target = self.velocity.copy()
        if self.state == "stop":
            target[:] = 0.0
        elif self.state == "turn" and turn_rot > 0.0:
            ang = float(np.clip(self.delta_theta * (frame - self.frame), -0.35, 0.35)) * turn_rot
            target = rotate_vec(self.velocity, ang)
        elif self.state in ("accel", "decel"):
            dt = float(frame - self.frame)
            target = self.velocity + self.acceleration * dt
            if float(target @ self.velocity) < 0.0:
                target[:] = 0.0
        shift = gain * (target - np.asarray(kf_velocity, dtype=np.float32))
        lim = cap_h * self.scale * self.height
        norm = float(np.linalg.norm(shift))
        if norm > lim and norm > 1e-9:
            shift *= lim / norm
        return shift


class OrigMotionCMC:
    """Original motion.py logic with CMC warp added (for exact apples-to-apples P1_orig+CMC)."""

    def __init__(self, fps=30.0):
        self.scale = 30.0 / max(1.0, float(fps))
        self.samples = deque(maxlen=7)
        self.previous = self.state = "warmup"
        self.frame = None
        self.height = 100.0
        self.velocity = np.zeros(2, dtype=np.float32)
        self.acceleration = np.zeros(2, dtype=np.float32)

    def warp(self, H):
        A, t = H[:2, :2].astype(np.float32), H[:2, 2].astype(np.float32)
        s = max(1e-6, float(np.linalg.norm(A[:, 0])))
        self.samples = deque(
            [(float(A[0, 0] * x + A[0, 1] * y + t[0]),
              float(A[1, 0] * x + A[1, 1] * y + t[1]), float(h * s))
             for x, y, h in self.samples],
            maxlen=7,
        )
        self.velocity = (A @ self.velocity).astype(np.float32)
        self.acceleration = (A @ self.acceleration).astype(np.float32)
        self.height *= s

    def observe(self, frame, center, height):
        if self.frame != frame - 1:
            self.samples.clear()
            self.previous = self.state = "warmup"
        self.frame = frame
        self.samples.append((*center, height))
        if len(self.samples) < 7:
            return
        data = np.array(self.samples, dtype=float)
        self.height = max(1.0, np.median(data[:, 2]))
        before, vel = np.diff(data[::3, :2], axis=0) / 3
        self.velocity = vel.astype(np.float32)
        self.acceleration = ((vel - before) / 3).astype(np.float32)
        u, v = np.linalg.norm([before, vel], axis=1) / self.height
        k = self.scale
        if v < 0.005 * k:
            candidate = "stop"
        elif u > 0.007 * k and v > 0.007 * k and before @ vel < 0.819152 * u * v * self.height ** 2:
            candidate = "turn"
        elif v - u > max(0.004 * k, 0.25 * u):
            candidate = "accel"
        elif u - v > max(0.004 * k, 0.25 * u):
            candidate = "decel"
        else:
            candidate = "move"
        if candidate == self.previous:
            self.state = candidate
        elif self.state == "warmup" or candidate != self.state:
            self.state = "move"
        self.previous = candidate

    def offset(self, frame, kf_velocity):
        if self.frame != frame - 1 or self.state in ("warmup", "move"):
            return np.zeros(2, dtype=np.float32)
        target = self.velocity
        if self.state == "stop":
            target = np.zeros(2, dtype=np.float32)
        elif self.state in ("accel", "decel"):
            target = self.velocity + self.acceleration
            if float(target @ self.velocity) < 0:
                target = np.zeros(2, dtype=np.float32)
        shift = 0.6 * (target - np.asarray(kf_velocity, dtype=np.float32))
        lim = 0.025 * self.scale * self.height
        norm = float(np.linalg.norm(shift))
        return shift * min(1.0, lim / max(1e-9, norm))


class _NSAKalmanProxy:
    def __init__(self, inner, confidence):
        self._inner = inner
        self._confidence = float(confidence)

    def update(self, mean, covariance, measurement, confidence=None):
        return self._inner.update(mean, covariance, measurement, confidence=self._confidence)

    def __getattr__(self, name):
        return getattr(self._inner, name)


class MotionV2Tracker(ReIDTracker):
    """Unified tracker for apples-to-apples PROP 1 ablation on old640 and 11m960."""

    def __init__(
        self,
        cfg,
        mode="p1_v2_cmc",
        fps=30.0,
        use_cmc=True,
        nsa_kalman=False,
        density_switch=None,
        base_th=0.45,
        base_w=0.15,
        dense_th=0.25,
        dense_w=0.25,
        cap_h=0.08,
        gain=0.8,
        stop_damp=0.25,
        decel_damp=0.80,
        turn_rot=0.5,
        max_gap=3,
    ):
        weight = 0.0 if mode in ("b0", "b0_cmc") else cfg["weight"]
        super().__init__(cfg["tracker"], weight, cfg["alpha"])
        self.policy_name = cfg.get("policy", "gated")
        self.mode = mode
        self.fps = float(fps)
        self.use_cmc = bool(use_cmc)
        self.nsa_kalman = bool(nsa_kalman)
        self.density_switch = density_switch
        self.base_th = base_th
        self.base_w = base_w
        self.dense_th = dense_th
        self.dense_w = dense_w
        self.cap_h = cap_h
        self.gain = gain
        self.stop_damp = stop_damp
        self.decel_damp = decel_damp
        self.turn_rot = turn_rot
        self.max_gap = max_gap

        self.history = {}
        self.counts = Counter()
        self.current_warp = None

    def _apply_match(self, track, det, activated, refind):
        if not self.nsa_kalman:
            return super()._apply_match(track, det, activated, refind)
        orig_kf = track.kalman_filter
        track.kalman_filter = _NSAKalmanProxy(orig_kf, det.score)
        try:
            return super()._apply_match(track, det, activated, refind)
        finally:
            track.kalman_filter = orig_kf

    def _pre_first_associate(self, strack_pool, unconfirmed, img, results_high):
        if self.use_cmc and self.current_warp is not None:
            multi_gmc_xyah(strack_pool, self.current_warp)
            multi_gmc_xyah(unconfirmed, self.current_warp)
            for hist in self.history.values():
                hist.warp(self.current_warp)

    def first_costs(self, strack_pool, detections):
        if self.mode in ("p1_orig_cmc", "p1_v2_cmc"):
            predicted = []
            lost_ids = {t.track_id for t in self.lost_stracks}
            for track in strack_pool:
                hist = self.history.get(track.track_id)
                if hist is not None:
                    self.counts[hist.state] += 1
                    if self.mode == "p1_orig_cmc":
                        if hist.frame == self.frame_id - 1 and hist.state not in ("warmup", "move"):
                            track = copy.copy(track)
                            track.mean = track.mean.copy()
                            track.mean[:2] += hist.offset(self.frame_id, track.mean[4:6])
                            self.counts["offset_applied"] += 1
                    else:
                        if hist.state not in ("warmup", "move") and (self.frame_id - hist.frame) <= self.max_gap:
                            track = copy.copy(track)
                            track.mean = track.mean.copy()
                            # Active velocity damping for stopping / coasting decelerating tracks
                            if hist.state == "stop":
                                track.mean[4:6] *= self.stop_damp
                                self.counts["stop_damped"] += 1
                            elif hist.state == "decel" and track.track_id in lost_ids:
                                track.mean[4:6] *= self.decel_damp
                                self.counts["decel_damped"] += 1
                            off = hist.offset(
                                self.frame_id, track.mean[4:6],
                                cap_h=self.cap_h, gain=self.gain,
                                turn_rot=self.turn_rot, max_age=self.max_gap,
                            )
                            if np.any(off != 0):
                                track.mean[:2] += off
                                self.counts["offset_applied"] += 1
                predicted.append(track)
            return super().first_costs(predicted, detections)
        return super().first_costs(strack_pool, detections)

    def update(self, boxes, image):
        if self.density_switch is not None and self.mode not in ("b0", "b0_cmc"):
            confs = np.asarray(boxes.conf, dtype=np.float32) if len(boxes) else np.empty(0, dtype=np.float32)
            if int((confs >= self.dense_th).sum()) >= self.density_switch:
                self.args.track_high_thresh = self.dense_th
                self.args.new_track_thresh = self.dense_th
                self.weight = self.dense_w
            else:
                self.args.track_high_thresh = self.base_th
                self.args.new_track_thresh = self.base_th
                self.weight = self.base_w

        output = super().update(boxes, image)

        if self.mode in ("p1_orig_cmc", "p1_v2_cmc"):
            live = {t.track_id for t in self.tracked_stracks + self.lost_stracks}
            for track in self.tracked_stracks:
                if track.frame_id != self.frame_id:
                    continue
                x, y, w, h = track.tlwh
                tid = track.track_id
                if tid not in self.history:
                    self.history[tid] = (
                        OrigMotionCMC(self.fps) if self.mode == "p1_orig_cmc"
                        else MotionV2(self.fps, max_gap=self.max_gap)
                    )
                self.history[tid].observe(self.frame_id, (x + 0.5 * w, y + 0.5 * h), h)
                # Persist stop damping into actual Kalman state for next-frame lost coasting
                if self.mode == "p1_v2_cmc" and self.history[tid].state == "stop":
                    track.mean[4:6] *= self.stop_damp
            self.history = {k: v for k, v in self.history.items() if k in live}
        return output


def evaluate_rich(work, lengths, method="P1", benchmark="MOT17"):
    dataset = trackeval.datasets.MotChallenge2DBox({
        "GT_FOLDER": str(work / "gt"),
        "TRACKERS_FOLDER": str(work / "trackers"),
        "TRACKERS_TO_EVAL": [method],
        "SKIP_SPLIT_FOL": True,
        "BENCHMARK": benchmark,
        "SEQ_INFO": lengths,
        "DO_PREPROC": True,
        "PRINT_CONFIG": False,
        "OUTPUT_FOLDER": str(work / "evaluation"),
    })
    evaluator = trackeval.Evaluator({
        "PRINT_CONFIG": False, "PLOT_CURVES": False, "PRINT_RESULTS": False,
        "TIME_PROGRESS": False, "BREAK_ON_ERROR": True,
        "LOG_ON_ERROR": str(work / "errors.log"),
    })
    metrics = [
        trackeval.metrics.HOTA(),
        trackeval.metrics.CLEAR({"PRINT_CONFIG": False}),
        trackeval.metrics.Identity({"PRINT_CONFIG": False}),
    ]
    results, _ = evaluator.evaluate([dataset], metrics)
    data = results[dataset.get_name()][method]
    rows = []
    for seq in [*lengths, "COMBINED_SEQ"]:
        res = data[seq]["pedestrian"]
        clear = res["CLEAR"]
        row = {
            "sequence": seq,
            "frames": sum(lengths.values()) if seq == "COMBINED_SEQ" else lengths[seq],
            "HOTA": round(float(res["HOTA"]["HOTA"].mean()) * 100, 4),
            "DetA": round(float(res["HOTA"]["DetA"].mean()) * 100, 4),
            "AssA": round(float(res["HOTA"]["AssA"].mean()) * 100, 4),
            "IDF1": round(float(res["Identity"]["IDF1"]) * 100, 4),
            "MOTA": round(float(clear["MOTA"]) * 100, 4),
            "IDSW": int(clear["IDSW"]),
            "CLR_TP": int(clear["CLR_TP"]),
            "CLR_FP": int(clear["CLR_FP"]),
            "CLR_FN": int(clear["CLR_FN"]),
            "Frag": int(clear["Frag"]),
        }
        rows.append(row)
    return rows


def load_old640_seq(split, name, n):
    det_path = ROOT / f"runs/b0/{split}/all/detections/{name}.jsonl"
    emb_path = ROOT / f"runs/b1/{split}/all/embeddings/{name}.npz"
    warp_path = ROOT / ("runs/exp_d/warps/tune_d4" if split == "tune" else "runs/exp_d/warps/MOT17_d4") / f"{name}.npy"
    warps = np.load(warp_path)
    with np.load(emb_path, allow_pickle=False) as z:
        vecs, offs = z["vectors"], z["offsets"]
    with det_path.open() as f:
        for i in range(n):
            rec = json.loads(f.readline())
            det = np.array(rec["xyxy_conf_cls"], dtype=np.float32).reshape(-1, 6)
            feat = vecs[offs[i]:offs[i + 1]]
            yield i, det, feat, warps[i]


def load_m960_seq(split, name, n):
    if split == "tune":
        with np.load(ROOT / f"runs/exp_h/tune_cache_m_960/{name}.npz", allow_pickle=False) as z:
            b, f, o = z["boxes"], z["vectors"], z["offsets"]
        warps = np.load(ROOT / f"runs/exp_h/tune_warps_m_960_d4/{name}.npy")
        for i in range(n):
            yield i, b[o[i]:o[i + 1]], f[o[i]:o[i + 1]], warps[i]
    else:
        warps = np.load(ROOT / f"runs/exp_e/warps/MOT17_d4/{name}.npy")
        for lo in range(0, n, CHUNK):
            cnt = min(CHUNK, n - lo)
            b, f, o = load_chunk(ROOT / f"runs/exp_e/cache/MOT17/960/{name}_{lo + 1:06}.npz", cnt)
            for j in range(cnt):
                idx = lo + j
                yield idx, b[o[j]:o[j + 1]], f[o[j]:o[j + 1]], warps[idx]


def run_ablation(det_name, split, seq_specs, loader_fn, base_cfg, mode, use_cmc, tag, tracker_kwargs=None, stride=1):
    tracker_kwargs = tracker_kwargs or {}
    work = RUNS / "eval" / det_name / split / tag
    arm_cache = work / "arm_rows.json"
    if arm_cache.exists():
        return json.loads(arm_cache.read_text())

    gt_base = ROOT / ("runs/b0/tune/all" if split == "tune" else "runs/b0/test/all")
    lengths = {}
    for name, n in seq_specs:
        eff_n = len(range(0, n, stride))
        lengths[name] = eff_n
        gt_dest = work / f"gt/{name}/gt/gt.txt"
        gt_dest.parent.mkdir(parents=True, exist_ok=True)
        if stride == 1:
            shutil.copyfile(gt_base / f"gt/{name}/gt/gt.txt", gt_dest)
        else:
            # Subsample GT frames consistently (frame 1, 3, 5, ... -> 1, 2, 3, ...)
            raw = np.loadtxt(gt_base / f"gt/{name}/gt/gt.txt", delimiter=",", ndmin=2)
            kept = raw[(raw[:, 0].astype(int) - 1) % stride == 0].copy()
            kept[:, 0] = (kept[:, 0].astype(int) - 1) // stride + 1
            np.savetxt(gt_dest, kept, delimiter=",", fmt=["%d", "%d", "%.2f", "%.2f", "%.2f", "%.2f", "%d", "%d", "%.6f"])

    counts = Counter()
    for name, n in seq_specs:
        fps = seq_fps(name) / stride
        tracker = MotionV2Tracker(base_cfg, mode=mode, fps=fps, use_cmc=use_cmc, **tracker_kwargs)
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
    static_rows = [r for r in rows if r["sequence"] in STATIC_SEQS]
    moving_rows = [r for r in rows if r["sequence"] in MOVING_SEQS]
    s_hota = round(float(np.average([r["HOTA"] for r in static_rows], weights=[r["frames"] for r in static_rows])), 4)
    m_hota = round(float(np.average([r["HOTA"] for r in moving_rows], weights=[r["frames"] for r in moving_rows])), 4)

    out_rows = [
        dict(
            detector=det_name,
            split=split,
            stride=stride,
            variant=tag,
            static_hota=s_hota if r["sequence"] == "COMBINED_SEQ" else "",
            moving_hota=m_hota if r["sequence"] == "COMBINED_SEQ" else "",
            offset_applied=counts.get("offset_applied", 0) if r["sequence"] == "COMBINED_SEQ" else "",
            stop_damped=counts.get("stop_damped", 0) if r["sequence"] == "COMBINED_SEQ" else "",
            **r,
        )
        for r in rows
    ]
    arm_cache.write_text(json.dumps(out_rows, indent=2), encoding="utf-8")
    comb = [r for r in out_rows if r["sequence"] == "COMBINED_SEQ"][0]
    print(
        f"[{det_name:7s}/{split:5s}/s{stride}] {tag:22s} | HOTA={comb['HOTA']:6.2f} AssA={comb['AssA']:6.2f} "
        f"IDF1={comb['IDF1']:6.2f} MOTA={comb['MOTA']:6.2f} IDSW={comb['IDSW']:4d} | stat={s_hota:5.2f} mov={m_hota:5.2f} off={counts.get('offset_applied',0)}",
        flush=True,
    )
    return out_rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw_cfg = json.loads((ROOT / "results/association/test_inputs.json").read_text())
    assoc_lock = json.loads((ROOT / "results/association/locked.json").read_text())
    exp_c = json.loads((ROOT / "results/exp_c/locked.json").read_text())
    p3 = exp_c["P3_fastcond"]

    cfg_old640 = copy.deepcopy(raw_cfg)
    cfg_old640["weight"] = assoc_lock["weight"]  # 0.25
    cfg_old640["policy"] = assoc_lock["policy"]  # gated

    cfg_m960 = copy.deepcopy(raw_cfg)
    cfg_m960["tracker"]["track_high_thresh"] = p3["track_high_thresh"]  # 0.45
    cfg_m960["tracker"]["new_track_thresh"] = p3["new_track_thresh"]    # 0.45
    cfg_m960["weight"] = p3["weight"]                                   # 0.15
    cfg_m960["policy"] = assoc_lock["policy"]                           # gated

    tune_specs = [(name, n) for name, n, _ in windows("tune")]
    test_specs = [(name, n) for name, n, _, _ in sequences("MOT17")]

    # 1. Tune grid strictly on MOT17 tune for BOTH detectors
    grid = []
    for cap_h in (0.06, 0.10):
        for stop_damp in (0.15, 0.35):
            for decel_damp in (0.75, 0.90):
                for turn_rot in (0.0, 0.5):
                    grid.append(dict(cap_h=cap_h, gain=0.8, stop_damp=stop_damp, decel_damp=decel_damp, turn_rot=turn_rot, max_gap=3))

    tune_table = []
    best_by_det = {}
    for det_name, loader_fn, base_cfg in (
        ("old640", load_old640_seq, cfg_old640),
        ("m960", load_m960_seq, cfg_m960),
    ):
        b1_tune = run_ablation(det_name, "tune", tune_specs, loader_fn, base_cfg, "b1_cmc", True, "b1_cmc")[-1]
        p1o_tune = run_ablation(det_name, "tune", tune_specs, loader_fn, base_cfg, "p1_orig_cmc", True, "p1_orig_cmc")[-1]
        tune_table.extend([b1_tune, p1o_tune])
        cands = []
        for idx, kw in enumerate(grid):
            tag = f"v2_c{kw['cap_h']}_s{kw['stop_damp']}_d{kw['decel_damp']}_t{kw['turn_rot']}"
            comb = run_ablation(det_name, "tune", tune_specs, loader_fn, base_cfg, "p1_v2_cmc", True, tag, kw)[-1]
            cands.append((kw, comb))
            tune_table.append(comb)
        best_kw, best_comb = max(cands, key=lambda x: (x[1]["HOTA"], x[1]["AssA"], x[1]["IDF1"], -x[1]["IDSW"]))
        best_by_det[det_name] = (best_kw, best_comb, b1_tune, p1o_tune)
        print(f"LOCKED {det_name}: {best_kw} | tune HOTA b1={b1_tune['HOTA']} p1o={p1o_tune['HOTA']} p1v2={best_comb['HOTA']}", flush=True)

    write(OUT / "tune_grid.csv", tune_table)

    # 2. Full side-by-side test ablation (locked settings, single pass)
    test_combined = []
    all_test_rows = []

    def add_test(det_name, loader_fn, base_cfg, mode, use_cmc, tag, kw=None, stride=1):
        rows = run_ablation(det_name, "test", test_specs, loader_fn, base_cfg, mode, use_cmc, tag, kw, stride=stride)
        all_test_rows.extend(rows)
        test_combined.append([r for r in rows if r["sequence"] == "COMBINED_SEQ"][0])

    # Old 640 detector
    old_kw = best_by_det["old640"][0]
    add_test("old640", load_old640_seq, cfg_old640, "b0", False, "B0")
    add_test("old640", load_old640_seq, cfg_old640, "b0_cmc", True, "B0_CMC")
    add_test("old640", load_old640_seq, cfg_old640, "b1_cmc", True, "B1_CMC")
    add_test("old640", load_old640_seq, cfg_old640, "p1_orig_cmc", True, "P1_orig_CMC")
    add_test("old640", load_old640_seq, cfg_old640, "p1_v2_cmc", True, "P1_v2_CMC", old_kw)

    # New 11m 960 detector
    m_kw = best_by_det["m960"][0]
    add_test("m960", load_m960_seq, cfg_m960, "b0", False, "B0")
    add_test("m960", load_m960_seq, cfg_m960, "b0_cmc", True, "B0_CMC")
    add_test("m960", load_m960_seq, cfg_m960, "b1_cmc", True, "B1_CMC")
    add_test("m960", load_m960_seq, cfg_m960, "p1_orig_cmc", True, "P1_orig_CMC")
    add_test("m960", load_m960_seq, cfg_m960, "p1_v2_cmc", True, "P1_v2_CMC", m_kw)
    combo_kw = dict(m_kw, nsa_kalman=True, density_switch=35, base_th=0.45, base_w=0.15, dense_th=0.25, dense_w=0.25)
    add_test("m960", load_m960_seq, cfg_m960, "p1_v2_cmc", True, "P1_v2_CMC_d35_NSA", combo_kw)

    # 3. 15 FPS (2x frame-skip) stress test on 11m detector
    add_test("m960", load_m960_seq, cfg_m960, "b0_cmc", True, "B0_CMC_15fps", stride=2)
    add_test("m960", load_m960_seq, cfg_m960, "b1_cmc", True, "B1_CMC_15fps", stride=2)
    add_test("m960", load_m960_seq, cfg_m960, "p1_orig_cmc", True, "P1_orig_CMC_15fps", stride=2)
    add_test("m960", load_m960_seq, cfg_m960, "p1_v2_cmc", True, "P1_v2_CMC_15fps", m_kw, stride=2)

    write(OUT / "test_combined.csv", test_combined)
    write(OUT / "test_all_sequences.csv", all_test_rows)

    summary = {
        "locked": {
            d: {"kwargs": best_by_det[d][0], "tune_b1_cmc": best_by_det[d][2],
                "tune_p1_orig_cmc": best_by_det[d][3], "tune_p1_v2_cmc": best_by_det[d][1]}
            for d in ("old640", "m960")
        },
        "test_combined": test_combined,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {OUT / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
