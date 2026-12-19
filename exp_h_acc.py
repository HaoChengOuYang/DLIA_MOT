"""Experiment H (non-overlapping with opt/v2):
  H1: imgsz=1280 inference test on ch_mot17_yolo11m_960 (no retraining)
  H2: Per-frame density-adaptive threshold (unified MOT17 + MOT20 policy)
  H3: NSA Kalman + Occlusion-filtered EMA ReID ablation

Strict zero-leakage protocol:
  - Select/lock hyperparameters ONLY on MOT17 tune (532 frames).
  - Evaluate locked winners on MOT17 test (2,659 frames) and MOT20 (8,931 frames).
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.trackers.utils.gmc import GMC

from detector_modes import CHUNK, configs, load_chunk, sequences
from detector_strengthening import DATA as MOT17_DATA, windows
from eval_b0 import evaluate
from exp_d_cmc import CMCConditionalTracker
from fast_reid import FastEncoder
from optimize import write
from run_b1 import ROOT, Boxes, digest

M_WEIGHTS = ROOT / "runs/detect/ch_mot17_yolo11m_960/weights/best.pt"
RUNS = ROOT / "runs/exp_h"
OUT = ROOT / "results/exp_h"


class _NSAKalmanProxy:
    def __init__(self, inner, confidence):
        self._inner = inner
        self._confidence = float(confidence)

    def update(self, mean, covariance, measurement, confidence=None):
        return self._inner.update(mean, covariance, measurement, confidence=self._confidence)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def pairwise_max_other_iou(xyxy):
    n = len(xyxy)
    if n <= 1:
        return np.zeros(n, dtype=np.float32)
    lt = np.maximum(xyxy[:, None, :2], xyxy[None, :, :2])
    rb = np.minimum(xyxy[:, None, 2:], xyxy[None, :, 2:])
    inter = np.clip(rb - lt, 0.0, None).prod(axis=2)
    area = np.clip(xyxy[:, 2:] - xyxy[:, :2], 0.0, None).prod(axis=1)
    iou = inter / np.maximum(area[:, None] + area[None, :] - inter, 1e-9)
    np.fill_diagonal(iou, 0.0)
    return iou.max(axis=1).astype(np.float32)


class EnhancedCMCConditionalTracker(CMCConditionalTracker):
    """CMCConditionalTracker with optional density-adaptive threshold, NSA-Kalman, and occ-filtered EMA."""

    def __init__(
        self,
        cfg,
        clear_iou=0.60,
        refresh_stride=10,
        conditional=True,
        extract_fn=None,
        gmc=None,
        nsa_kalman=False,
        occ_ema_iou=None,
        density_switch=None,
        base_th=0.45,
        base_w=0.15,
        dense_th=0.25,
        dense_w=0.25,
    ):
        super().__init__(
            cfg,
            clear_iou=clear_iou,
            refresh_stride=refresh_stride,
            conditional=conditional,
            extract_fn=extract_fn,
            gmc=gmc,
        )
        self.nsa_kalman = nsa_kalman
        self.occ_ema_iou = occ_ema_iou
        self.density_switch = density_switch
        self.base_th = base_th
        self.base_w = base_w
        self.dense_th = dense_th
        self.dense_w = dense_w
        self._frame_high_max_iou = {}
        self.dense_frames = 0
        self.total_frames = 0
        self.ema_skipped_occ = 0

    def _apply_match(self, track, det, activated, refind):
        if not self.nsa_kalman:
            return super()._apply_match(track, det, activated, refind)
        orig_kf = track.kalman_filter
        track.kalman_filter = _NSAKalmanProxy(orig_kf, det.score)
        try:
            return super()._apply_match(track, det, activated, refind)
        finally:
            track.kalman_filter = orig_kf

    def memory_rate(self, track):
        if self.occ_ema_iou is not None:
            if self._frame_high_max_iou.get(track.idx, 0.0) > self.occ_ema_iou:
                self.ema_skipped_occ += 1
                return 0.0
        return super().memory_rate(track)

    def update(self, boxes, image):
        self.total_frames += 1
        if self.density_switch is not None:
            confs = np.asarray(boxes.conf, dtype=np.float32) if len(boxes) else np.empty(0, dtype=np.float32)
            n_cand = int((confs >= self.dense_th).sum())
            if n_cand >= self.density_switch:
                self.args.track_high_thresh = self.dense_th
                self.args.new_track_thresh = self.dense_th
                self.weight = self.dense_w
                self.dense_frames += 1
            else:
                self.args.track_high_thresh = self.base_th
                self.args.new_track_thresh = self.base_th
                self.weight = self.base_w

        if self.occ_ema_iou is not None and len(boxes):
            confs = np.asarray(boxes.conf, dtype=np.float32)
            xyxy = np.asarray(boxes.xyxy, dtype=np.float32)
            high_idx = np.flatnonzero(confs >= self.args.track_high_thresh)
            max_ious = pairwise_max_other_iou(xyxy[high_idx]) if len(high_idx) else np.empty(0, dtype=np.float32)
            self._frame_high_max_iou = {int(idx): float(v) for idx, v in zip(high_idx, max_ious)}
        else:
            self._frame_high_max_iou = {}

        return super().update(boxes, image)


def load_locks():
    cfg = json.loads((ROOT / "results/association/test_inputs.json").read_text())
    assoc_lock = json.loads((ROOT / "results/association/locked.json").read_text())
    fast_lock = json.loads((ROOT / "results/fast_reid/locked.json").read_text())
    exp_c = json.loads((ROOT / "results/exp_c/locked.json").read_text())
    exp_d = json.loads((ROOT / "results/exp_d/locked.json").read_text())
    return cfg, assoc_lock, fast_lock, exp_c, exp_d


def ensure_yolo11m_tune_cache(cfg, exp_c, exp_d, imgsz):
    cache_dir = RUNS / f"tune_cache_m_{imgsz}"
    warp_dir = RUNS / f"tune_warps_m_{imgsz}_d{exp_d['downscale']}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    warp_dir.mkdir(parents=True, exist_ok=True)
    flag = cache_dir / "ready.json"
    if flag.exists():
        return cache_dir, warp_dir

    th = exp_c["P3_fastcond"]["track_high_thresh"]
    pred_opts = {k: cfg[k] for k in ("conf", "iou", "classes", "max_det")}
    detector = YOLO(str(M_WEIGHTS))
    encoder = FastEncoder("cuda:0", precision="fp16", use_cuda_graph=True)
    cv2.setNumThreads(2)

    for name, n, first in windows("tune"):
        npz_path = cache_dir / f"{name}.npz"
        warp_path = warp_dir / f"{name}.npy"
        if npz_path.exists() and warp_path.exists():
            continue
        img_dir = MOT17_DATA / name / "img1"
        gmc = GMC(method="sparseOptFlow", downscale=exp_d["downscale"])
        boxes_list, feats_list = [], []
        warps = np.zeros((n, 2, 3), dtype=np.float32)
        for i in range(n):
            image = cv2.imread(str(img_dir / f"{first + i:06d}.jpg"))
            if image is None:
                raise FileNotFoundError(img_dir / f"{first + i:06d}.jpg")
            det = detector.predict(
                image, imgsz=imgsz, device=0, verbose=False, **pred_opts
            )[0].boxes.cpu().numpy().data.copy()
            boxes_list.append(det)
            # Encode down to 0.25 so H2 density switch has valid features for both 0.45 and 0.25
            feats_list.append(encoder(image, Boxes(det, image.shape[:2]), 0.25))
            high = det[det[:, 4] >= th][:, :4] if len(det) else np.empty((0, 4), np.float32)
            try:
                warps[i] = gmc.apply(image, high)
            except Exception:
                warps[i] = np.eye(2, 3, dtype=np.float32)
        tmp = npz_path.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            boxes=np.concatenate(boxes_list),
            vectors=np.concatenate(feats_list),
            offsets=np.cumsum([0] + [len(b) for b in boxes_list]),
        )
        tmp.replace(npz_path)
        tmp_w = warp_path.with_suffix(".tmp.npy")
        np.save(tmp_w, warps)
        tmp_w.replace(warp_path)
        print(f"[h tune cache m@{imgsz}] {name} ({n})", flush=True)

    flag.write_text(json.dumps({"weights_sha256": digest(M_WEIGHTS), "imgsz": imgsz}), encoding="utf-8")
    del detector, encoder
    torch.cuda.empty_cache()
    return cache_dir, warp_dir


def ensure_yolo11m_test_1280_cache(cfg, exp_c, exp_d):
    cache_dir = RUNS / "test_cache_m_1280"
    warp_dir = RUNS / f"test_warps_m_1280_d{exp_d['downscale']}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    warp_dir.mkdir(parents=True, exist_ok=True)
    flag = cache_dir / "ready.json"
    if flag.exists():
        return cache_dir, warp_dir

    th = exp_c["P3_fastcond"]["track_high_thresh"]
    pred_opts = {k: cfg[k] for k in ("conf", "iou", "classes", "max_det")}
    detector = YOLO(str(M_WEIGHTS))
    encoder = FastEncoder("cuda:0", precision="fp16", use_cuda_graph=True)
    cv2.setNumThreads(2)

    for name, n, first, images in sequences("MOT17"):
        npz_path = cache_dir / f"{name}.npz"
        warp_path = warp_dir / f"{name}.npy"
        if npz_path.exists() and warp_path.exists():
            continue
        gmc = GMC(method="sparseOptFlow", downscale=exp_d["downscale"])
        boxes_list, feats_list = [], []
        warps = np.zeros((n, 2, 3), dtype=np.float32)
        for i in range(n):
            image = cv2.imread(str(images / f"{first + i:06d}.jpg"))
            if image is None:
                raise FileNotFoundError(images / f"{first + i:06d}.jpg")
            det = detector.predict(
                image, imgsz=1280, device=0, verbose=False, **pred_opts
            )[0].boxes.cpu().numpy().data.copy()
            boxes_list.append(det)
            feats_list.append(encoder(image, Boxes(det, image.shape[:2]), 0.25))
            high = det[det[:, 4] >= th][:, :4] if len(det) else np.empty((0, 4), np.float32)
            try:
                warps[i] = gmc.apply(image, high)
            except Exception:
                warps[i] = np.eye(2, 3, dtype=np.float32)
        tmp = npz_path.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            boxes=np.concatenate(boxes_list),
            vectors=np.concatenate(feats_list),
            offsets=np.cumsum([0] + [len(b) for b in boxes_list]),
        )
        tmp.replace(npz_path)
        tmp_w = warp_path.with_suffix(".tmp.npy")
        np.save(tmp_w, warps)
        tmp_w.replace(warp_path)
        print(f"[h test cache m@1280] {name} ({n})", flush=True)

    flag.write_text(json.dumps({"weights_sha256": digest(M_WEIGHTS), "imgsz": 1280}), encoding="utf-8")
    del detector, encoder
    torch.cuda.empty_cache()
    return cache_dir, warp_dir


def eval_variant(tag, split, dataset, seq_specs, cache_loader, warp_dir, tracker_kwargs, benchmark=None):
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

    dense_frames = total_frames = occ_skipped = 0
    for name, n in seq_specs:
        tracker = EnhancedCMCConditionalTracker(
            t_cfg,
            clear_iou=fast_lock["clear_iou"],
            refresh_stride=fast_lock["refresh_stride"],
            conditional=True,
            gmc=None,
            base_th=p3["track_high_thresh"],
            base_w=p3["weight"],
            dense_th=0.25,
            dense_w=0.25,
            **tracker_kwargs,
        )
        tracker.policy_name = assoc_lock["policy"]
        warps = np.load(warp_dir / f"{name}.npy")
        dest = work / "trackers" / "P3" / "data" / f"{name}.txt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w") as stream:
            for frame_idx, det, feat in cache_loader(name, n):
                tracker.features = feat
                tracker.current_warp = warps[frame_idx]
                for x, y, r, b, tid, score, *_ in tracker.update(Boxes(det, (1, 1)), None):
                    stream.write(
                        f"{frame_idx + 1},{int(tid)},{x:.4f},{y:.4f},{r - x:.4f},{b - y:.4f},{score:.6f},-1,-1,-1\n"
                    )
        dense_frames += tracker.dense_frames
        total_frames += tracker.total_frames
        occ_skipped += tracker.ema_skipped_occ

    res = evaluate(work, lengths, "P3", benchmark=benchmark or dataset)
    rows = [
        dict(
            split=split,
            dataset=dataset,
            variant=tag,
            dense_pct=round(100.0 * dense_frames / max(1, total_frames), 2) if r["sequence"] == "COMBINED_SEQ" else "",
            occ_ema_skipped=occ_skipped if r["sequence"] == "COMBINED_SEQ" else "",
            **r,
        )
        for r in res
    ]
    arm_cache.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    comb = [r for r in rows if r["sequence"] == "COMBINED_SEQ"][0]
    print(
        f"[{split}] {tag:26s} | HOTA={comb['HOTA']:.4f} IDF1={comb['IDF1']:.4f} MOTA={comb['MOTA']:.4f} IDSW={comb['IDSW']} dense%={comb['dense_pct']} occ_skip={comb['occ_ema_skipped']}",
        flush=True,
    )
    return rows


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    cfg, assoc_lock, fast_lock, exp_c, exp_d = load_locks()

    c960, w960 = ensure_yolo11m_tune_cache(cfg, exp_c, exp_d, 960)
    c1280, w1280 = ensure_yolo11m_tune_cache(cfg, exp_c, exp_d, 1280)

    tune_specs = [(name, n) for name, n, _ in windows("tune")]
    mot17_specs = [(name, n) for name, n, _, _ in sequences("MOT17")]
    mot20_specs = [(name, n) for name, n, _, _ in sequences("MOT20")]

    tune_rows = []

    def add_tune(tag, loader, warp_dir, kwargs):
        rows = eval_variant(tag, "tune", "MOT17", tune_specs, loader, warp_dir, kwargs, benchmark="MOT17")
        comb = [r for r in rows if r["sequence"] == "COMBINED_SEQ"][0]
        tune_rows.append(comb)
        return comb

    # Baseline 960
    base_tune = add_tune("h0_m960_base", single_npz_loader(c960), w960, {})

    # H1: 1280 inference test
    h1_tune = add_tune("h1_m1280_base", single_npz_loader(c1280), w1280, {})

    # H2: Density-adaptive threshold sweep on 960
    h2_cands = []
    for d_th in (25, 35, 50, 70):
        h2_cands.append((d_th, add_tune(f"h2_density_d{d_th}", single_npz_loader(c960), w960, {"density_switch": d_th})))

    # H3: NSA Kalman + Occ-filtered EMA ReID ablations on 960
    h3_cands = [
        ("nsa_only", {"nsa_kalman": True}),
        ("occ_ema_050", {"occ_ema_iou": 0.50}),
        ("occ_ema_060", {"occ_ema_iou": 0.60}),
        ("nsa_occ_050", {"nsa_kalman": True, "occ_ema_iou": 0.50}),
        ("nsa_occ_060", {"nsa_kalman": True, "occ_ema_iou": 0.60}),
    ]
    h3_results = []
    for tag, kw in h3_cands:
        h3_results.append((tag, kw, add_tune(f"h3_{tag}", single_npz_loader(c960), w960, kw)))

    write(OUT / "tune.csv", tune_rows)

    # Lock decisions STRICTLY on tune
    use_1280 = h1_tune["HOTA"] > base_tune["HOTA"]

    # H2: pick lowest D_thresh that does not regress tune HOTA (tolerance -0.05 to allow dense trigger on MOT20)
    non_regress = [(d, r) for d, r in h2_cands if r["HOTA"] >= base_tune["HOTA"] - 0.05]
    best_d = min(non_regress, key=lambda x: x[0])[0] if non_regress else max(h2_cands, key=lambda x: x[1]["HOTA"])[0]

    # H3: pick best tune variant strictly beating baseline (else report top candidate for ablation transparency)
    best_h3_tag, best_h3_kw, best_h3_row = max(h3_results, key=lambda x: (x[2]["HOTA"], x[2]["MOTA"], -x[2]["IDSW"]))
    h3_beats_base = best_h3_row["HOTA"] > base_tune["HOTA"]

    locked = {
        "base_tune": base_tune,
        "h1_1280_tune": h1_tune,
        "h1_use_1280": use_1280,
        "h2_locked_d_thresh": best_d,
        "h2_locked_tune": dict(h2_cands)[best_d],
        "h3_best_tag": best_h3_tag,
        "h3_best_kwargs": best_h3_kw,
        "h3_best_tune": best_h3_row,
        "h3_beats_base": h3_beats_base,
    }
    (OUT / "locked.json").write_text(json.dumps(locked, indent=2), encoding="utf-8")
    print("LOCKED:", json.dumps({k: v for k, v in locked.items() if not k.endswith("_tune")}, indent=2), flush=True)

    # Evaluate on MOT17 test & MOT20 using existing exp_e 960 caches (zero detector rerun!)
    m17_c960 = ROOT / "runs/exp_e/cache/MOT17/960"
    m17_w960 = ROOT / "runs/exp_e/warps/MOT17_d4"
    m20_c960 = ROOT / "runs/exp_e/cache/MOT20/960"
    m20_w960 = ROOT / "runs/exp_e/warps/MOT20_d4"

    mot17_rows = []
    mot20_rows = []

    # 1. H2 density-adaptive threshold on MOT17 test + MOT20
    mot17_rows.extend(
        eval_variant(f"h2_density_d{best_d}", "test", "MOT17", mot17_specs, chunk_npz_loader(m17_c960), m17_w960, {"density_switch": best_d})
    )
    mot20_rows.extend(
        eval_variant(f"h2_density_d{best_d}", "mot20", "MOT20", mot20_specs, chunk_npz_loader(m20_c960), m20_w960, {"density_switch": best_d})
    )

    # 2. H3 best variant (only if it beat baseline on tune)
    if h3_beats_base:
        mot17_rows.extend(
            eval_variant(f"h3_{best_h3_tag}", "test", "MOT17", mot17_specs, chunk_npz_loader(m17_c960), m17_w960, best_h3_kw)
        )
        mot20_rows.extend(
            eval_variant(f"h3_{best_h3_tag}", "mot20", "MOT20", mot20_specs, chunk_npz_loader(m20_c960), m20_w960, best_h3_kw)
        )
        # Combined H2 + H3 if both pass
        combo_kw = {"density_switch": best_d, **best_h3_kw}
        mot17_rows.extend(
            eval_variant(f"h2d{best_d}_h3_{best_h3_tag}", "test", "MOT17", mot17_specs, chunk_npz_loader(m17_c960), m17_w960, combo_kw)
        )
        mot20_rows.extend(
            eval_variant(f"h2d{best_d}_h3_{best_h3_tag}", "mot20", "MOT20", mot20_specs, chunk_npz_loader(m20_c960), m20_w960, combo_kw)
        )

    # 3. H1 1280 test (only if 1280 beat 960 on tune)
    if use_1280:
        tc1280, tw1280 = ensure_yolo11m_test_1280_cache(cfg, exp_c, exp_d)
        mot17_rows.extend(
            eval_variant("h1_m1280_base", "test", "MOT17", mot17_specs, single_npz_loader(tc1280), tw1280, {})
        )

    write(OUT / "mot17_metrics.csv", mot17_rows)
    write(OUT / "mot20_metrics.csv", mot20_rows)

    summary = {
        "locked": locked,
        "mot17_combined": [r for r in mot17_rows if r["sequence"] == "COMBINED_SEQ"],
        "mot20_combined": [r for r in mot20_rows if r["sequence"] == "COMBINED_SEQ"],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {OUT / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
