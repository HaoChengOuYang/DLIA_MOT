"""Experiment F: YOLO FP16 (half=True) accuracy parity and FPS/VRAM benchmark."""
import argparse
import configparser
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from detector_modes import configs, sequences
from eval_b0 import evaluate
from fast_reid import ConditionalCombinedTracker, FastEncoder, fast_tracker_for
from optimize import write
from run_b1 import ROOT, Boxes, digest
from track20 import tracker_for

WEIGHTS = ROOT / "runs/detect/ch_mot17_yolo11s_960/weights/best.pt"
RUNS = ROOT / "runs/exp_f"
OUT = ROOT / "results/exp_f"


def eval_fp16_mot17(cfg):
    lock = json.loads((ROOT / "results/association/locked.json").read_text())
    fast_lock = json.loads((ROOT / "results/fast_reid/locked.json").read_text())
    exp_c_path = ROOT / "results/exp_c/locked.json"
    exp_c = json.loads(exp_c_path.read_text()) if exp_c_path.exists() else None

    p3_th = exp_c["P3_fastcond"]["track_high_thresh"] if exp_c else cfg["tracker"]["track_high_thresh"]
    p3_w = exp_c["P3_fastcond"]["weight"] if exp_c else lock["weight"]
    b0_th = exp_c["B0"]["track_high_thresh"] if exp_c else cfg["tracker"]["track_high_thresh"]

    seqs = sequences("MOT17")
    lengths = {name: n for name, n, _, _ in seqs}
    pred_opts = {k: cfg[k] for k in ("conf", "iou", "classes", "max_det")}

    # Cache FP16 YOLO detections + FastEncoder embeddings once
    cache_dir = RUNS / "mot17_fp16_det_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    if not (cache_dir / "ready.json").exists():
        detector = YOLO(str(WEIGHTS))
        encoder = FastEncoder("cuda:0", precision="fp16", use_cuda_graph=True)
        cv2.setNumThreads(2)
        min_th = min(p3_th, b0_th)
        for name, n, first, images in seqs:
            path = cache_dir / f"{name}.npz"
            if path.exists():
                continue
            boxes, features = [], []
            for i in range(n):
                image = cv2.imread(str(images / f"{first + i:06d}.jpg"))
                if image is None:
                    raise FileNotFoundError(images / f"{first + i:06d}.jpg")
                det = detector.predict(
                    image, imgsz=960, device=0, half=True, verbose=False, **pred_opts
                )[0].boxes.cpu().numpy().data.copy()
                boxes.append(det)
                features.append(encoder(image, Boxes(det, image.shape[:2]), min_th))
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, boxes=np.concatenate(boxes), vectors=np.concatenate(features),
                     offsets=np.cumsum([0] + [len(b) for b in boxes]))
            tmp.replace(path)
            print("exp_f fp16 cache", name, n, flush=True)
        (cache_dir / "ready.json").write_text(json.dumps({"weights_sha256": digest(WEIGHTS)}))

    rows = []
    for method in ("B0_yolo_fp16", "P3_fastcond_yolo_fp16"):
        work = RUNS / "eval" / method
        arm_cache = work / "arm_rows.json"
        if arm_cache.exists():
            rows.extend(json.loads(arm_cache.read_text()))
            continue

        tracker_name = "B0" if method.startswith("B0") else "P3"
        for name in lengths:
            gt = Path(f"gt/{name}/gt/gt.txt")
            (work / gt).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / "runs/b0/test/all" / gt, work / gt)

        for name, n, _, _ in seqs:
            if tracker_name == "B0":
                from run_b0 import BYTETracker, IterableSimpleNamespace
                t_args = dict(cfg["tracker"], track_high_thresh=b0_th, new_track_thresh=b0_th)
                tracker = BYTETracker(IterableSimpleNamespace(**t_args))
            else:
                t_cfg = json.loads(json.dumps(cfg))
                t_cfg["tracker"]["track_high_thresh"] = p3_th
                t_cfg["tracker"]["new_track_thresh"] = p3_th
                t_cfg["weight"] = p3_w
                tracker = ConditionalCombinedTracker(
                    t_cfg, clear_iou=fast_lock["clear_iou"],
                    refresh_stride=fast_lock["refresh_stride"], conditional=True,
                )
                tracker.policy_name = lock["policy"]

            with np.load(cache_dir / f"{name}.npz", allow_pickle=False) as z:
                dets, vecs, offs = z["boxes"], z["vectors"], z["offsets"]
            dest = work / "trackers" / tracker_name / "data" / f"{name}.txt"
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("w") as stream:
                for i in range(n):
                    det = dets[offs[i]:offs[i + 1]]
                    feat = vecs[offs[i]:offs[i + 1]]
                    if tracker_name != "B0":
                        tracker.features = feat
                    for x, y, r, b, tid, score, *_ in tracker.update(Boxes(det, (1, 1)), None):
                        stream.write(f"{i + 1},{int(tid)},{x:.4f},{y:.4f},{r - x:.4f},{b - y:.4f},{score:.6f},-1,-1,-1\n")

        arm_rows = [
            dict(dataset="MOT17", mode="global960", method=method, **r)
            for r in evaluate(work, lengths, tracker_name, benchmark="MOT17")
        ]
        arm_cache.write_text(json.dumps(arm_rows, indent=2))
        rows.extend(arm_rows)

    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "mot17_metrics.csv", rows)
    print("Saved", OUT / "mot17_metrics.csv", flush=True)
    return rows


def bench_worker(variant, repeat):
    cfg = json.loads((ROOT / "results/association/test_inputs.json").read_text())
    fast_lock = json.loads((ROOT / "results/fast_reid/locked.json").read_text())
    exp_c_path = ROOT / "results/exp_c/locked.json"
    exp_c = json.loads(exp_c_path.read_text()) if exp_c_path.exists() else None
    lock = json.loads((ROOT / "results/association/locked.json").read_text())

    is_fp16 = variant.endswith("_fp16")
    is_b0 = variant.startswith("B0")
    detector = YOLO(str(WEIGHTS))
    encoder = None if is_b0 else FastEncoder("cuda:0", precision="fp16", use_cuda_graph=True)
    pred_opts = {k: cfg[k] for k in ("conf", "iou", "classes", "max_det")}
    cv2.setNumThreads(2)
    sync = torch.cuda.synchronize
    warmup, frames = 20, 80

    if is_b0:
        th = exp_c["B0"]["track_high_thresh"] if exp_c else cfg["tracker"]["track_high_thresh"]
    else:
        th = exp_c["P3_fastcond"]["track_high_thresh"] if exp_c else cfg["tracker"]["track_high_thresh"]
        w = exp_c["P3_fastcond"]["weight"] if exp_c else lock["weight"]

    rows = []
    for name in ("MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-05-FRCNN"):
        folder = ROOT / "data/raw/MOT17/train" / name
        info = configparser.ConfigParser()
        info.read(folder / "seqinfo.ini")
        length = info["Sequence"].getint("seqLength")
        first = length // 2 + 1

        state = {"image": None, "boxes": None, "osnet_ms": 0.0}
        if is_b0:
            from run_b0 import BYTETracker, IterableSimpleNamespace
            tracker = BYTETracker(IterableSimpleNamespace(**dict(cfg["tracker"], track_high_thresh=th, new_track_thresh=th)))
        else:
            t_cfg = json.loads(json.dumps(cfg))
            t_cfg["tracker"]["track_high_thresh"] = th
            t_cfg["tracker"]["new_track_thresh"] = th
            t_cfg["weight"] = w

            def extract_fn(indices):
                t0 = perf_counter()
                out = encoder(state["image"], state["boxes"], th, indices=indices)
                if indices:
                    sync()
                state["osnet_ms"] += 1000 * (perf_counter() - t0)
                return out

            tracker = ConditionalCombinedTracker(
                t_cfg, clear_iou=fast_lock["clear_iou"],
                refresh_stride=fast_lock["refresh_stride"], conditional=True, extract_fn=extract_fn,
            )
            tracker.policy_name = lock["policy"]

        for i in range(warmup + frames):
            if i == warmup:
                sync()
                torch.cuda.reset_peak_memory_stats()
            frame = first + i
            start = perf_counter()
            image = cv2.imread(str(folder / "img1" / f"{frame:06d}.jpg"))
            decoded = perf_counter()
            pred = detector.predict(
                image, imgsz=960, device=0, half=is_fp16, verbose=False, **pred_opts
            )[0]
            boxes = pred.boxes.cpu().numpy()
            sync()
            detected = perf_counter()

            if is_b0:
                tracks = tracker.update(boxes, image)
                done = perf_counter()
                osnet_ms = 0.0
                tracking_ms = 1000 * (done - detected)
            else:
                state["image"] = image
                state["boxes"] = boxes
                state["osnet_ms"] = 0.0
                tracks = tracker.update(boxes, image)
                done = perf_counter()
                osnet_ms = state["osnet_ms"]
                tracking_ms = 1000 * (done - detected) - osnet_ms

            if i >= warmup:
                rows.append(dict(
                    method=variant, repeat=repeat, sequence=name, frame=frame,
                    decode_ms=1000 * (decoded - start),
                    yolo_ms=1000 * (detected - decoded),
                    osnet_ms=osnet_ms,
                    tracking_ms=tracking_ms,
                    total_ms=1000 * (done - start),
                    detections=len(boxes), tracks=len(tracks),
                    peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                    peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                ))
        print("exp_f bench", variant, repeat, name, flush=True)

    perf_dir = OUT / "performance"
    perf_dir.mkdir(parents=True, exist_ok=True)
    with (perf_dir / f"{variant}_{repeat}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run_benchmark_suite():
    perf_dir = OUT / "performance"
    perf_dir.mkdir(parents=True, exist_ok=True)
    arms = ("B0_yolo_fp32", "B0_yolo_fp16", "P3_fastcond_yolo_fp32", "P3_fastcond_yolo_fp16")
    for repeat in (1, 2, 3):
        ordered = list(reversed(arms)) if repeat == 2 else list(arms)
        for variant in ordered:
            dest = perf_dir / f"{variant}_{repeat}.csv"
            if dest.exists() and sum(1 for _ in dest.open()) == 241:
                print("skip bench", variant, repeat, flush=True)
                continue
            subprocess.run(
                [sys.executable, "-u", __file__, "--bench-worker", variant, "--repeat", str(repeat)],
                check=True,
            )

    summary = []
    for variant in arms:
        repeats = [list(csv.DictReader((perf_dir / f"{variant}_{r}.csv").open(newline=""))) for r in (1, 2, 3)]
        rows = sum(repeats, [])
        lat = [float(r["total_ms"]) for r in rows]
        rfps = [1000 / np.mean([float(r["total_ms"]) for r in run]) for run in repeats]
        summary.append({
            "method": variant,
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
        })
    write(perf_dir / "summary.csv", summary)
    print("Saved", perf_dir / "summary.csv", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-worker", default=None)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--bench-only", action="store_true")
    args = parser.parse_args()
    if args.bench_worker:
        bench_worker(args.bench_worker, args.repeat)
        return
    cfg, _ = configs()
    if not args.bench_only:
        eval_fp16_mot17(cfg)
    run_benchmark_suite()


if __name__ == "__main__":
    main()
