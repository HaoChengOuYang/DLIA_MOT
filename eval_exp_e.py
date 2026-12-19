"""Evaluate Experiment E (ch_mot17_yolo11m_960) on MOT17 test and MOT20, plus FPS/VRAM benchmark."""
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
from ultralytics.trackers.utils.gmc import GMC

from detector_modes import CHUNK, configs, load_chunk, sequences
from eval_b0 import evaluate
from exp_d_cmc import CMCByteTracker, CMCConditionalTracker, build_warps
from fast_reid import ConditionalCombinedTracker, FastEncoder
from optimize import write
from run_b0 import BYTETracker, IterableSimpleNamespace
from run_b1 import ROOT, Boxes, digest

WEIGHTS = ROOT / "runs/detect/ch_mot17_yolo11m_960/weights/best.pt"
RUNS = ROOT / "runs/exp_e"
OUT = ROOT / "results/exp_e"


def build_cache_960(dataset, cfg, weights_path):
    out = RUNS / "cache" / dataset / "960"
    out.mkdir(parents=True, exist_ok=True)
    w_sha = digest(weights_path)
    provenance = {"dataset": dataset, "input_size": 960, "weights_sha256": w_sha,
                  "conf": cfg["conf"], "iou": cfg["iou"], "classes": cfg["classes"],
                  "max_det": cfg["max_det"], "osnet_sha256": cfg["osnet_sha256"]}
    stamp = out / "config.json"
    if stamp.exists() and json.loads(stamp.read_text()) != provenance:
        raise ValueError(f"Mismatched exp_e cache: {out}")
    stamp.write_text(json.dumps(provenance, indent=2))

    detector, encoder = None, None
    pred_opts = {k: cfg[k] for k in ("conf", "iou", "classes", "max_det")}
    thresh = cfg["tracker"]["track_high_thresh"]
    cv2.setNumThreads(2)
    hashes = {}
    for name, n, first, images in sequences(dataset):
        for lo in range(0, n, CHUNK):
            length = min(CHUNK, n - lo)
            path = out / f"{name}_{lo + 1:06}.npz"
            if path.exists():
                load_chunk(path, length)
            else:
                if detector is None:
                    detector = YOLO(str(weights_path))
                    encoder = FastEncoder("cuda:0", precision="fp16", use_cuda_graph=True)
                boxes, features = [], []
                for i in range(lo, lo + length):
                    image = cv2.imread(str(images / f"{first + i:06d}.jpg"))
                    if image is None:
                        raise FileNotFoundError(images / f"{first + i:06d}.jpg")
                    det = detector.predict(image, imgsz=960, device=0, verbose=False, **pred_opts)[0].boxes.cpu().numpy().data.copy()
                    boxes.append(det)
                    features.append(encoder(image, Boxes(det, image.shape[:2]), thresh))
                temp = path.with_suffix(".tmp.npz")
                np.savez(temp, boxes=np.concatenate(boxes), vectors=np.concatenate(features),
                         offsets=np.cumsum([0] + [len(row) for row in boxes]))
                load_chunk(temp, length)
                temp.replace(path)
            hashes[path.name] = digest(path)
            print("exp_e cache", dataset, name, lo + length, n, flush=True)
    (out / "sha256.json").write_text(json.dumps(hashes, indent=2))


def eval_dataset(dataset, cfg, weights_path):
    build_cache_960(dataset, cfg, weights_path)
    lock = json.loads((ROOT / "results/association/locked.json").read_text())
    fast_lock = json.loads((ROOT / "results/fast_reid/locked.json").read_text())
    exp_c = json.loads((ROOT / "results/exp_c/locked.json").read_text())
    exp_d = json.loads((ROOT / "results/exp_d/locked.json").read_text())

    seqs = sequences(dataset)
    lengths = {name: n for name, n, _, _ in seqs}
    gt_base = ROOT / ("runs/b0/test/all" if dataset == "MOT17" else "runs/mot20")
    cache_dir = RUNS / "cache" / dataset / "960"

    def det_loader(name, n):
        out = []
        for lo in range(0, n, CHUNK):
            cnt = min(CHUNK, n - lo)
            b, _, o = load_chunk(cache_dir / f"{name}_{lo + 1:06}.npz", cnt)
            for j in range(cnt):
                out.append(b[o[j]:o[j + 1]])
        return out

    # Precompute warps for Exp E under runs/exp_e/warps
    ds = exp_d["downscale"]
    warp_dir = RUNS / "warps" / f"{dataset}_d{ds}"
    warp_dir.mkdir(parents=True, exist_ok=True)
    th_c = exp_c["P3_fastcond"]["track_high_thresh"]
    for name, n, first, img_dir in seqs:
        wp = warp_dir / f"{name}.npy"
        if wp.exists() and np.load(wp).shape == (n, 2, 3):
            continue
        gmc = GMC(method="sparseOptFlow", downscale=ds)
        warps = np.zeros((n, 2, 3), dtype=np.float32)
        dets = det_loader(name, n)
        for i in range(n):
            img = cv2.imread(str(img_dir / f"{first + i:06d}.jpg"))
            xyxy = dets[i]
            high = xyxy[xyxy[:, 4] >= th_c][:, :4] if len(xyxy) else np.empty((0, 4), np.float32)
            try:
                warps[i] = gmc.apply(img, high)
            except Exception:
                warps[i] = np.eye(2, 3, dtype=np.float32)
        np.save(wp, warps)

    arms = [
        ("B0", False, False),
        ("P3_fastcond", False, False),
        ("P3_fastcond_cd", True, True),
    ]
    rows = []
    for variant, use_c, use_cmc in arms:
        work = RUNS / "eval" / dataset / variant
        arm_cache = work / "arm_rows.json"
        if arm_cache.exists():
            rows.extend(json.loads(arm_cache.read_text()))
            continue

        tracker_name = "B0" if variant == "B0" else "P3"
        t_cfg = json.loads(json.dumps(cfg))
        if use_c:
            t_cfg["tracker"]["track_high_thresh"] = exp_c["P3_fastcond"]["track_high_thresh"]
            t_cfg["tracker"]["new_track_thresh"] = exp_c["P3_fastcond"]["new_track_thresh"]
            t_cfg["weight"] = exp_c["P3_fastcond"]["weight"]
        else:
            t_cfg["weight"] = lock["weight"]

        for name in lengths:
            gt = Path(f"gt/{name}/gt/gt.txt")
            (work / gt).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(gt_base / gt, work / gt)

        agg = {"eligible": 0, "extracted": 0, "skipped": 0}
        for name, n, _, _ in seqs:
            if variant == "B0":
                tracker = BYTETracker(IterableSimpleNamespace(**t_cfg["tracker"]))
            elif use_cmc:
                tracker = CMCConditionalTracker(
                    t_cfg, clear_iou=fast_lock["clear_iou"],
                    refresh_stride=fast_lock["refresh_stride"], conditional=True,
                )
                tracker.policy_name = lock["policy"]
            else:
                tracker = ConditionalCombinedTracker(
                    t_cfg, clear_iou=fast_lock["clear_iou"],
                    refresh_stride=fast_lock["refresh_stride"], conditional=True,
                )
                tracker.policy_name = lock["policy"]

            warps = np.load(warp_dir / f"{name}.npy") if use_cmc else None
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
                        if use_cmc:
                            tracker.current_warp = warps[frame - 1]
                        if variant != "B0":
                            tracker.features = feat
                        for x, y, r, b, tid, score, *_ in tracker.update(Boxes(det, (1, 1)), None):
                            stream.write(f"{frame},{int(tid)},{x:.4f},{y:.4f},{r - x:.4f},{b - y:.4f},{score:.6f},-1,-1,-1\n")
            if variant != "B0":
                for k in agg:
                    agg[k] += tracker.reid_stats[k]

        skip_pct = round(100.0 * agg["skipped"] / max(1, agg["eligible"]), 2) if variant != "B0" else ""
        arm_rows = [
            dict(dataset=dataset, mode="global960", method=variant, **r,
                 skip_pct=skip_pct if r["sequence"] == "COMBINED_SEQ" else "")
            for r in evaluate(work, lengths, tracker_name, benchmark=dataset)
        ]
        arm_cache.write_text(json.dumps(arm_rows, indent=2))
        rows.extend(arm_rows)

    out_dir = OUT / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    write(out_dir / "sequence_metrics.csv", rows)
    print("Saved", out_dir / "sequence_metrics.csv", flush=True)


def bench_worker(variant, repeat):
    cfg = json.loads((ROOT / "results/association/test_inputs.json").read_text())
    fast_lock = json.loads((ROOT / "results/fast_reid/locked.json").read_text())
    lock = json.loads((ROOT / "results/association/locked.json").read_text())
    is_fp16 = variant.endswith("_fp16")
    is_b0 = variant.startswith("B0")
    detector = YOLO(str(WEIGHTS))
    encoder = None if is_b0 else FastEncoder("cuda:0", precision="fp16", use_cuda_graph=True)
    pred_opts = {k: cfg[k] for k in ("conf", "iou", "classes", "max_det")}
    th = cfg["tracker"]["track_high_thresh"]
    cv2.setNumThreads(2)
    sync = torch.cuda.synchronize
    warmup, frames = 20, 80

    rows = []
    for name in ("MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-05-FRCNN"):
        folder = ROOT / "data/raw/MOT17/train" / name
        info = configparser.ConfigParser()
        info.read(folder / "seqinfo.ini")
        first = info["Sequence"].getint("seqLength") // 2 + 1
        state = {"image": None, "boxes": None, "osnet_ms": 0.0}
        if is_b0:
            tracker = BYTETracker(IterableSimpleNamespace(**cfg["tracker"]))
        else:
            t_cfg = json.loads(json.dumps(cfg))
            t_cfg["weight"] = lock["weight"]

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
            pred = detector.predict(image, imgsz=960, device=0, half=is_fp16, verbose=False, **pred_opts)[0]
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
                    decode_ms=1000 * (decoded - start), yolo_ms=1000 * (detected - decoded),
                    osnet_ms=osnet_ms, tracking_ms=tracking_ms, total_ms=1000 * (done - start),
                    detections=len(boxes), tracks=len(tracks),
                    peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                    peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                ))
        print("exp_e bench", variant, repeat, name, flush=True)

    perf_dir = OUT / "performance"
    perf_dir.mkdir(parents=True, exist_ok=True)
    with (perf_dir / f"{variant}_{repeat}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run_benchmark_suite():
    perf_dir = OUT / "performance"
    perf_dir.mkdir(parents=True, exist_ok=True)
    arms = ("B0_fp32", "B0_fp16", "P3_fastcond_fp32", "P3_fastcond_fp16")
    for repeat in (1, 2, 3):
        ordered = list(reversed(arms)) if repeat == 2 else list(arms)
        for variant in ordered:
            dest = perf_dir / f"{variant}_{repeat}.csv"
            if dest.exists() and sum(1 for _ in dest.open()) == 241:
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
            "method": variant, "frames": len(rows),
            "fps": round(1000 / np.mean(lat), 3),
            "fps_min": round(min(rfps), 3), "fps_max": round(max(rfps), 3),
            "mean_ms": round(np.mean(lat), 3), "median_ms": round(np.median(lat), 3),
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
    if not WEIGHTS.exists():
        raise FileNotFoundError(WEIGHTS)
    cfg, _ = configs()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "config.json").write_text(json.dumps({"weights": str(WEIGHTS), "weights_sha256": digest(WEIGHTS)}, indent=2))
    if not args.bench_only:
        eval_dataset("MOT17", cfg, WEIGHTS)
        eval_dataset("MOT20", cfg, WEIGHTS)
    run_benchmark_suite()


if __name__ == "__main__":
    main()
