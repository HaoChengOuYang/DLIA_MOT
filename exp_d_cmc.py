"""Experiment D: Camera Motion Compensation (GMC sparseOptFlow) on top of Experiment C."""
import argparse
import configparser
import csv
import json
import shutil
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.trackers.utils.gmc import GMC


def multi_gmc_xyah(stracks, H):
    """Apply a 2x3 affine homography to KalmanFilterXYAH tracks [x, y, a, h, vx, vy, va, vh]."""
    if not stracks:
        return
    R = H[:2, :2].astype(np.float32)
    t = H[:2, 2].astype(np.float32)
    sy = max(1e-6, float(np.linalg.norm(R[:, 1])))
    sx = max(1e-6, float(np.linalg.norm(R[:, 0])))
    a_scale = sx / sy

    # Build 8x8 Jacobian for [x, y, a, h, vx, vy, va, vh]
    M = np.eye(8, dtype=np.float32)
    M[0:2, 0:2] = R
    M[4:6, 4:6] = R
    M[2, 2] = a_scale
    M[6, 6] = a_scale
    M[3, 3] = sy
    M[7, 7] = sy

    means = np.asarray([st.mean for st in stracks], dtype=np.float32)
    covs = np.asarray([st.covariance for st in stracks], dtype=np.float32)
    means = np.matmul(M, means[..., None])[..., 0]
    means[:, :2] += t
    covs = np.matmul(np.matmul(M, covs), np.ascontiguousarray(M.T))
    for st, mean, cov in zip(stracks, means, covs):
        st.mean, st.covariance = mean, cov

from benchmark_tracking import detect_frame
from detector_modes import CHUNK, configs, load_chunk, sequences
from detector_strengthening import DATA as MOT17_DATA, windows
from eval_b0 import evaluate
from fast_reid import ConditionalCombinedTracker, FastEncoder
from optimize import write
from run_b0 import BYTETracker, IterableSimpleNamespace
from run_b1 import ROOT, Boxes, digest

WEIGHTS = ROOT / "runs/detect/ch_mot17_yolo11s_960/weights/best.pt"
RUNS = ROOT / "runs/exp_d"
OUT = ROOT / "results/exp_d"


class CMCByteTracker(BYTETracker):
    def __init__(self, config, gmc=None):
        super().__init__(IterableSimpleNamespace(**config))
        self.gmc = gmc
        self.current_warp = None

    def _pre_first_associate(self, strack_pool, unconfirmed, img, results_high):
        if self.current_warp is not None:
            warp = self.current_warp
        elif self.gmc is not None and img is not None:
            try:
                warp = self.gmc.apply(img, results_high.xyxy)
            except Exception:
                warp = np.eye(2, 3, dtype=np.float32)
        else:
            return
        multi_gmc_xyah(strack_pool, warp)
        multi_gmc_xyah(unconfirmed, warp)


class CMCConditionalTracker(ConditionalCombinedTracker):
    def __init__(self, cfg, clear_iou=0.60, refresh_stride=10, conditional=True, extract_fn=None, gmc=None):
        super().__init__(cfg, clear_iou=clear_iou, refresh_stride=refresh_stride,
                         conditional=conditional, extract_fn=extract_fn)
        self.gmc = gmc
        self.current_warp = None

    def _pre_first_associate(self, strack_pool, unconfirmed, img, results_high):
        if self.current_warp is not None:
            warp = self.current_warp
        elif self.gmc is not None and img is not None:
            try:
                warp = self.gmc.apply(img, results_high.xyxy)
            except Exception:
                warp = np.eye(2, 3, dtype=np.float32)
        else:
            return
        multi_gmc_xyah(strack_pool, warp)
        multi_gmc_xyah(unconfirmed, warp)


def build_warps(split_name, seq_list, det_loader, thresh, downscale):
    out = RUNS / "warps" / f"{split_name}_d{downscale}"
    out.mkdir(parents=True, exist_ok=True)
    for name, n, first, img_dir in seq_list:
        path = out / f"{name}.npy"
        if path.exists():
            arr = np.load(path)
            if arr.shape == (n, 2, 3):
                continue
        gmc = GMC(method="sparseOptFlow", downscale=downscale)
        warps = np.zeros((n, 2, 3), dtype=np.float32)
        dets = det_loader(name, n)
        for i in range(n):
            img = cv2.imread(str(img_dir / f"{first + i:06d}.jpg"))
            if img is None:
                raise FileNotFoundError(img_dir / f"{first + i:06d}.jpg")
            xyxy = dets[i]
            high = xyxy[xyxy[:, 4] >= thresh][:, :4] if len(xyxy) else np.empty((0, 4), np.float32)
            try:
                warps[i] = gmc.apply(img, high)
            except Exception:
                warps[i] = np.eye(2, 3, dtype=np.float32)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, warps)
        tmp.replace(path)
        print("warps", split_name, f"d={downscale}", name, n, flush=True)
    return out


def tune_cmc(cfg, exp_c_locked):
    lock = json.loads((ROOT / "results/association/locked.json").read_text())
    fast_lock = json.loads((ROOT / "results/fast_reid/locked.json").read_text())
    p3_choice = exp_c_locked["P3_fastcond"]
    th = p3_choice["track_high_thresh"]
    tune_seqs = [(name, n, first, MOT17_DATA / name / "img1") for name, n, first in windows("tune")]
    lengths = {name: n for name, n, _, _ in tune_seqs}

    def tune_det_loader(name, n):
        b, _, o = load_chunk(ROOT / f"runs/exp_c/tune_cache/{name}_960.npz", n)
        return [b[o[i]:o[i + 1]] for i in range(n)]

    warp_dirs = {
        None: None,
        2: build_warps("tune", tune_seqs, tune_det_loader, th, 2),
        4: build_warps("tune", tune_seqs, tune_det_loader, th, 4),
    }

    t_cfg = json.loads(json.dumps(cfg))
    t_cfg["tracker"]["track_high_thresh"] = th
    t_cfg["tracker"]["new_track_thresh"] = th
    t_cfg["weight"] = p3_choice["weight"]

    rows = []
    for ds in (None, 2, 4):
        tag = "no_cmc" if ds is None else f"sparseOptFlow_d{ds}"
        work = RUNS / "tune_eval" / tag
        arm_cache = work / "arm_row.json"
        if arm_cache.exists():
            rows.append(json.loads(arm_cache.read_text()))
            continue

        for name in lengths:
            gt = Path(f"gt/{name}/gt/gt.txt")
            (work / gt).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / "runs/b0/tune/all" / gt, work / gt)

        for name, n, _, _ in tune_seqs:
            tracker = CMCConditionalTracker(
                t_cfg, clear_iou=fast_lock["clear_iou"],
                refresh_stride=fast_lock["refresh_stride"], conditional=True, gmc=None,
            )
            tracker.policy_name = lock["policy"]
            b960, f960, o960 = load_chunk(ROOT / f"runs/exp_c/tune_cache/{name}_960.npz", n)
            warps = np.load(warp_dirs[ds] / f"{name}.npy") if ds is not None else None
            dest = work / "trackers/P3/data" / f"{name}.txt"
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("w") as stream:
                for i in range(n):
                    tracker.features = f960[o960[i]:o960[i + 1]]
                    tracker.current_warp = warps[i] if warps is not None else None
                    for x, y, r, b, tid, score, *_ in tracker.update(Boxes(b960[o960[i]:o960[i + 1]], (1, 1)), None):
                        stream.write(
                            f"{i + 1},{int(tid)},{x:.4f},{y:.4f},{r - x:.4f},{b - y:.4f},{score:.6f},-1,-1,-1\n"
                        )
        comb = evaluate(work, lengths, "P3")[-1]
        row = dict(cmc=tag, downscale=0 if ds is None else ds, **comb)
        arm_cache.write_text(json.dumps(row, indent=2))
        rows.append(row)
        print("exp_d tune", tag, "HOTA=", row["HOTA"], "IDSW=", row["IDSW"], flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "tune.csv", rows)
    cmc_candidates = [r for r in rows if r["downscale"] > 0]
    best_cmc = max(cmc_candidates, key=lambda r: (r["HOTA"], r["MOTA"], -r["IDSW"]))
    locked = {
        "downscale": best_cmc["downscale"],
        "method": "sparseOptFlow",
        "tune_no_cmc": rows[0],
        "tune_best_cmc": best_cmc,
    }
    (OUT / "locked.json").write_text(json.dumps(locked, indent=2))
    print("EXP D LOCKED downscale=", locked["downscale"], "HOTA=", best_cmc["HOTA"])
    return locked


def eval_cmc(dataset, cfg, exp_c_locked, downscale):
    lock = json.loads((ROOT / "results/association/locked.json").read_text())
    fast_lock = json.loads((ROOT / "results/fast_reid/locked.json").read_text())
    seqs = sequences(dataset)
    lengths = {name: n for name, n, _, _ in seqs}
    gt_base = ROOT / ("runs/b0/test/all" if dataset == "MOT17" else "runs/mot20")
    cache_dir = ROOT / "runs/exp_b/cache" / dataset / "960"

    def cache_det_loader(name, n):
        out = []
        for lo in range(0, n, CHUNK):
            cnt = min(CHUNK, n - lo)
            b, _, o = load_chunk(cache_dir / f"{name}_{lo + 1:06}.npz", cnt)
            for j in range(cnt):
                out.append(b[o[j]:o[j + 1]])
        return out

    th_p3 = exp_c_locked["P3_fastcond"]["track_high_thresh"]
    warp_dir = build_warps(dataset, seqs, cache_det_loader, th_p3, downscale)

    rows = []
    for method in ("B0_cmc", "P3_fastcond_cmc"):
        work = RUNS / "eval" / dataset / method
        arm_cache = work / "arm_rows.json"
        if arm_cache.exists():
            print("exp_d skip arm", dataset, method, flush=True)
            rows.extend(json.loads(arm_cache.read_text()))
            continue

        base_method = "B0" if method == "B0_cmc" else "P3_fastcond"
        choice = exp_c_locked[base_method]
        t_cfg = json.loads(json.dumps(cfg))
        t_cfg["tracker"]["track_high_thresh"] = choice["track_high_thresh"]
        t_cfg["tracker"]["new_track_thresh"] = choice["new_track_thresh"]
        t_cfg["weight"] = choice["weight"]
        tracker_name = "B0" if base_method == "B0" else "P3"

        for name in lengths:
            gt = Path(f"gt/{name}/gt/gt.txt")
            (work / gt).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(gt_base / gt, work / gt)

        agg = {"eligible": 0, "extracted": 0, "skipped": 0}
        for name, n, _, _ in seqs:
            if base_method == "B0":
                tracker = CMCByteTracker(t_cfg["tracker"])
            else:
                tracker = CMCConditionalTracker(
                    t_cfg, clear_iou=fast_lock["clear_iou"],
                    refresh_stride=fast_lock["refresh_stride"], conditional=True,
                )
                tracker.policy_name = lock["policy"]

            warps = np.load(warp_dir / f"{name}.npy")
            dest = work / "trackers" / tracker_name / "data" / f"{name}.txt"
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("w") as stream:
                for lo in range(0, n, CHUNK):
                    cnt = min(CHUNK, n - lo)
                    b960, f960, o960 = load_chunk(cache_dir / f"{name}_{lo + 1:06}.npz", cnt)
                    for j in range(cnt):
                        frame = lo + j + 1
                        det = b960[o960[j]:o960[j + 1]]
                        feat = f960[o960[j]:o960[j + 1]]
                        tracker.current_warp = warps[frame - 1]
                        if base_method != "B0":
                            tracker.features = feat
                        for x, y, r, b, tid, score, *_ in tracker.update(Boxes(det, (1, 1)), None):
                            stream.write(
                                f"{frame},{int(tid)},{x:.4f},{y:.4f},{r - x:.4f},{b - y:.4f},{score:.6f},-1,-1,-1\n"
                            )
            if base_method != "B0":
                for k in agg:
                    agg[k] += tracker.reid_stats[k]

        skip_pct = round(100.0 * agg["skipped"] / max(1, agg["eligible"]), 2) if base_method != "B0" else ""
        arm_rows = [
            dict(dataset=dataset, mode="global960", method=method, downscale=downscale, **r,
                 skip_pct=skip_pct if r["sequence"] == "COMBINED_SEQ" else "")
            for r in evaluate(work, lengths, tracker_name, benchmark=dataset)
        ]
        arm_cache.write_text(json.dumps(arm_rows, indent=2))
        rows.extend(arm_rows)

    write(OUT / f"{dataset.lower()}_metrics.csv", rows)
    print("Saved", OUT / f"{dataset.lower()}_metrics.csv", flush=True)


def run_benchmark_worker(method, repeat, downscale):
    cfg = json.loads((ROOT / "results/association/test_inputs.json").read_text())
    exp_c_locked = json.loads((ROOT / "results/exp_c/locked.json").read_text())
    lock = json.loads((ROOT / "results/association/locked.json").read_text())
    fast_lock = json.loads((ROOT / "results/fast_reid/locked.json").read_text())

    base_method = "B0" if method == "B0_cmc" else "P3_fastcond"
    choice = exp_c_locked[base_method]
    t_cfg = json.loads(json.dumps(cfg))
    t_cfg["tracker"]["track_high_thresh"] = choice["track_high_thresh"]
    t_cfg["tracker"]["new_track_thresh"] = choice["new_track_thresh"]
    t_cfg["weight"] = choice["weight"]

    detector = YOLO(str(WEIGHTS))
    encoder = FastEncoder("cuda:0", precision="fp16", use_cuda_graph=True) if base_method != "B0" else None
    pred_opts = {k: cfg[k] for k in ("conf", "iou", "classes", "max_det")}
    thresh = choice["track_high_thresh"]
    cv2.setNumThreads(2)
    sync = torch.cuda.synchronize
    warmup, frames = 20, 80

    rows = []
    for name in ("MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-05-FRCNN"):
        folder = ROOT / "data/raw/MOT17/train" / name
        info = configparser.ConfigParser()
        info.read(folder / "seqinfo.ini")
        length = info["Sequence"].getint("seqLength")
        first = length // 2 + 1
        gmc = GMC(method="sparseOptFlow", downscale=downscale)

        state = {"image": None, "boxes": None, "osnet_ms": 0.0}
        if base_method == "B0":
            tracker = CMCByteTracker(t_cfg["tracker"], gmc=gmc)
        else:
            def extract_fn(indices):
                t0 = perf_counter()
                out = encoder(state["image"], state["boxes"], thresh, indices=indices)
                if indices:
                    sync()
                state["osnet_ms"] += 1000 * (perf_counter() - t0)
                return out

            tracker = CMCConditionalTracker(
                t_cfg, clear_iou=fast_lock["clear_iou"],
                refresh_stride=fast_lock["refresh_stride"], conditional=True,
                extract_fn=extract_fn, gmc=gmc,
            )
            tracker.policy_name = lock["policy"]

        for i in range(warmup + frames):
            if i == warmup:
                sync()
                torch.cuda.reset_peak_memory_stats()
            frame = first + i
            start = perf_counter()
            image = cv2.imread(str(folder / "img1" / f"{frame:06d}.jpg"))
            if image is None:
                raise ValueError((name, frame))
            decoded = perf_counter()
            boxes, _ = detect_frame(detector, image, "global960", pred_opts)
            sync()
            detected = perf_counter()

            state["image"] = image
            state["boxes"] = boxes
            state["osnet_ms"] = 0.0
            tracks = tracker.update(boxes, image)
            done = perf_counter()
            osnet_ms = state["osnet_ms"]
            tracking_ms = 1000 * (done - detected) - osnet_ms

            if i >= warmup:
                rows.append(dict(
                    mode="global960", method=method, repeat=repeat, sequence=name, frame=frame,
                    decode_ms=1000 * (decoded - start),
                    yolo_ms=1000 * (detected - decoded),
                    osnet_ms=osnet_ms,
                    tracking_ms=tracking_ms,
                    total_ms=1000 * (done - start),
                    detections=len(boxes), tracks=len(tracks),
                    peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                    peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                ))
        print("exp_d bench", method, repeat, name, flush=True)

    perf_dir = OUT / "performance"
    perf_dir.mkdir(parents=True, exist_ok=True)
    with (perf_dir / f"{method}_{repeat}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run_benchmark_suite(downscale):
    import subprocess
    import sys

    perf_dir = OUT / "performance"
    perf_dir.mkdir(parents=True, exist_ok=True)
    arms = ("B0_cmc", "P3_fastcond_cmc")
    for repeat in (1, 2, 3):
        ordered = list(reversed(arms)) if repeat == 2 else list(arms)
        for method in ordered:
            dest = perf_dir / f"{method}_{repeat}.csv"
            if dest.exists() and sum(1 for _ in dest.open()) == 241:
                print("skip bench", method, repeat, flush=True)
                continue
            subprocess.run(
                [sys.executable, "-u", __file__, "--bench-worker", method,
                 "--repeat", str(repeat), "--downscale", str(downscale)],
                check=True,
            )

    mot17_rows = list(csv.DictReader((OUT / "mot17_metrics.csv").open(newline="")))
    mot20_rows = list(csv.DictReader((OUT / "mot20_metrics.csv").open(newline="")))
    mot17 = {r["method"]: r for r in mot17_rows if r["sequence"] == "COMBINED_SEQ"}
    mot20 = {r["method"]: r for r in mot20_rows if r["sequence"] == "COMBINED_SEQ"}

    summary = []
    for method in arms:
        repeats = [list(csv.DictReader((perf_dir / f"{method}_{r}.csv").open(newline=""))) for r in (1, 2, 3)]
        rows = sum(repeats, [])
        lat = [float(r["total_ms"]) for r in rows]
        rfps = [1000 / np.mean([float(r["total_ms"]) for r in run]) for run in repeats]
        m17, m20 = mot17[method], mot20[method]
        summary.append({
            "mode": "global960",
            "method": method,
            "frames": len(rows),
            "fps": round(1000 / np.mean(lat), 3),
            "fps_min": round(min(rfps), 3),
            "fps_max": round(max(rfps), 3),
            "mean_ms": round(np.mean(lat), 3),
            "median_ms": round(np.median(lat), 3),
            "p95_ms": round(np.percentile(lat, 95), 3),
            "decode_ms": round(np.mean([float(r["decode_ms"]) for r in rows]), 3),
            "yolo_ms": round(np.mean([float(r["yolo_ms"]) for r in rows]), 3),
            "osnet_ms": round(np.mean([float(r["osnet_ms"]) for r in rows]), 3),
            "tracking_ms": round(np.mean([float(r["tracking_ms"]) for r in rows]), 3),
            "peak_allocated_mib": round(max(float(r["peak_allocated_mib"]) for r in rows), 2),
            "peak_reserved_mib": round(max(float(r["peak_reserved_mib"]) for r in rows), 2),
            "MOT17_HOTA": m17["HOTA"], "MOT17_IDF1": m17["IDF1"], "MOT17_MOTA": m17["MOTA"], "MOT17_IDSW": m17["IDSW"],
            "MOT20_HOTA": m20["HOTA"], "MOT20_IDF1": m20["IDF1"], "MOT20_MOTA": m20["MOTA"], "MOT20_IDSW": m20["IDSW"],
        })
    write(perf_dir / "summary.csv", summary)
    print("Saved", perf_dir / "summary.csv", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-worker", default=None)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--downscale", type=int, default=2)
    parser.add_argument("--bench-only", action="store_true")
    args = parser.parse_args()

    if args.bench_worker:
        run_benchmark_worker(args.bench_worker, args.repeat, args.downscale)
        return

    cfg, _ = configs()
    exp_c_locked = json.loads((ROOT / "results/exp_c/locked.json").read_text())
    if not args.bench_only:
        locked = tune_cmc(cfg, exp_c_locked)
        eval_cmc("MOT17", cfg, exp_c_locked, locked["downscale"])
        eval_cmc("MOT20", cfg, exp_c_locked, locked["downscale"])
    else:
        locked = json.loads((OUT / "locked.json").read_text())
    run_benchmark_suite(locked["downscale"])


if __name__ == "__main__":
    main()
