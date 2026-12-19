"""Experiment G: TensorRT FP16 export, MOT17 accuracy parity, and matched FPS/VRAM benchmark."""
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

from detector_modes import configs, sequences
from eval_b0 import evaluate
from exp_d_cmc import CMCByteTracker, CMCConditionalTracker
from fast_reid import FastEncoder
from optimize import write
from run_b1 import ROOT, Boxes, digest

MODELS = {
    "yolo11s": {
        "pt": ROOT / "runs/detect/ch_mot17_yolo11s_960/weights/best.pt",
        "engine": ROOT / "runs/detect/ch_mot17_yolo11s_960/weights/best.engine",
    },
    "yolo11m": {
        "pt": ROOT / "runs/detect/ch_mot17_yolo11m_960/weights/best.pt",
        "engine": ROOT / "runs/detect/ch_mot17_yolo11m_960/weights/best.engine",
    },
}

RUNS = ROOT / "runs/exp_g_trt"
OUT = ROOT / "results/exp_g_trt"

ARMS = (
    ("yolo11s_pt_fp32_p3cd", "yolo11s", "pt", "p3cd"),
    ("yolo11s_trt_fp16_p3cd", "yolo11s", "engine", "p3cd"),
    ("yolo11m_pt_fp32_p3cd", "yolo11m", "pt", "p3cd"),
    ("yolo11m_trt_fp16_p3cd", "yolo11m", "engine", "p3cd"),
    ("yolo11s_trt_fp16_b0cmc", "yolo11s", "engine", "b0cmc"),
    ("yolo11m_trt_fp16_b0cmc", "yolo11m", "engine", "b0cmc"),
)


class TimedGMC:
    """Thin wrapper around Ultralytics GMC to time sparseOptFlow calls."""

    def __init__(self, inner, state):
        self._inner = inner
        self._state = state

    def apply(self, raw_frame, dets=None):
        t0 = perf_counter()
        warp = self._inner.apply(raw_frame, dets)
        self._state["cmc_ms"] += 1000.0 * (perf_counter() - t0)
        return warp


def load_locks():
    cfg = json.loads((ROOT / "results/association/test_inputs.json").read_text())
    assoc_lock = json.loads((ROOT / "results/association/locked.json").read_text())
    fast_lock = json.loads((ROOT / "results/fast_reid/locked.json").read_text())
    exp_c = json.loads((ROOT / "results/exp_c/locked.json").read_text())
    exp_d = json.loads((ROOT / "results/exp_d/locked.json").read_text())
    return cfg, assoc_lock, fast_lock, exp_c, exp_d


def export_engines(force=False):
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {}
    dummy = np.zeros((960, 960, 3), dtype=np.uint8)
    for name, paths in MODELS.items():
        pt_path = paths["pt"]
        eng_path = paths["engine"]
        if not pt_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {pt_path}")
        if force or not eng_path.is_file():
            print(f"[export] {name}: {pt_path} -> TensorRT FP16 (imgsz=960, workspace=4)...", flush=True)
            t0 = perf_counter()
            model = YOLO(str(pt_path))
            exported = model.export(
                format="engine", imgsz=960, half=True, device=0, workspace=4, simplify=True
            )
            dt = perf_counter() - t0
            print(f"[export] {name} done in {dt:.1f}s -> {exported}", flush=True)
            exported_path = Path(str(exported))
            if exported_path.resolve() != eng_path.resolve() and exported_path.is_file():
                shutil.copy2(exported_path, eng_path)
        else:
            print(f"[export] skip {name} (exists: {eng_path})", flush=True)

        # Verify dummy 960x960 inference
        det = YOLO(str(eng_path), task="detect")
        res = det.predict(dummy, imgsz=960, device=0, verbose=False)
        _ = res[0].boxes.cpu().numpy()
        torch.cuda.synchronize()
        meta[name] = {
            "pt_path": str(pt_path.relative_to(ROOT)),
            "pt_sha256": digest(pt_path),
            "pt_mb": round(pt_path.stat().st_size / 2**20, 2),
            "engine_path": str(eng_path.relative_to(ROOT)),
            "engine_sha256": digest(eng_path),
            "engine_mb": round(eng_path.stat().st_size / 2**20, 2),
            "dummy_verify": "ok",
        }
        print(f"[verify] {name} engine OK ({meta[name]['engine_mb']} MiB)", flush=True)
        del det
        torch.cuda.empty_cache()

    (OUT / "engines.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def eval_trt_mot17():
    cfg, assoc_lock, fast_lock, exp_c, exp_d = load_locks()
    p3_choice = exp_c["P3_fastcond"]
    th = p3_choice["track_high_thresh"]
    w = p3_choice["weight"]
    downscale = exp_d["downscale"]
    pred_opts = {k: cfg[k] for k in ("conf", "iou", "classes", "max_det")}
    seqs = sequences("MOT17")
    lengths = {name: n for name, n, _, _ in seqs}

    rows = []
    for model_name in ("yolo11s", "yolo11m"):
        eng_path = MODELS[model_name]["engine"]
        cache_dir = RUNS / "cache" / f"{model_name}_trt_fp16"
        warp_dir = RUNS / "warps" / f"{model_name}_trt_fp16_d{downscale}"
        cache_dir.mkdir(parents=True, exist_ok=True)
        warp_dir.mkdir(parents=True, exist_ok=True)

        ready_flag = cache_dir / "ready.json"
        if not ready_flag.exists():
            detector = YOLO(str(eng_path), task="detect")
            encoder = FastEncoder("cuda:0", precision="fp16", use_cuda_graph=True)
            cv2.setNumThreads(2)
            for name, n, first, images in seqs:
                npz_path = cache_dir / f"{name}.npz"
                warp_path = warp_dir / f"{name}.npy"
                if npz_path.exists() and warp_path.exists():
                    continue
                gmc = GMC(method="sparseOptFlow", downscale=downscale)
                boxes_list, feats_list = [], []
                warps = np.zeros((n, 2, 3), dtype=np.float32)
                for i in range(n):
                    image = cv2.imread(str(images / f"{first + i:06d}.jpg"))
                    if image is None:
                        raise FileNotFoundError(images / f"{first + i:06d}.jpg")
                    det = detector.predict(
                        image, imgsz=960, device=0, verbose=False, **pred_opts
                    )[0].boxes.cpu().numpy().data.copy()
                    boxes_list.append(det)
                    feats_list.append(encoder(image, Boxes(det, image.shape[:2]), th))
                    high = det[det[:, 4] >= th][:, :4] if len(det) else np.empty((0, 4), np.float32)
                    try:
                        warps[i] = gmc.apply(image, high)
                    except Exception:
                        warps[i] = np.eye(2, 3, dtype=np.float32)
                tmp_npz = npz_path.with_suffix(".tmp.npz")
                np.savez(
                    tmp_npz,
                    boxes=np.concatenate(boxes_list) if sum(len(b) for b in boxes_list) else np.empty((0, 6), np.float32),
                    vectors=np.concatenate(feats_list) if sum(len(f) for f in feats_list) else np.empty((0, 512), np.float32),
                    offsets=np.cumsum([0] + [len(b) for b in boxes_list]),
                )
                tmp_npz.replace(npz_path)
                tmp_w = warp_path.with_suffix(".tmp.npy")
                np.save(tmp_w, warps)
                tmp_w.replace(warp_path)
                print(f"[eval cache] {model_name}_trt_fp16 {name} ({n} frames)", flush=True)
            ready_flag.write_text(json.dumps({"engine_sha256": digest(eng_path)}), encoding="utf-8")
            del detector, encoder
            torch.cuda.empty_cache()

        method = f"{model_name}_trt_fp16_p3cd"
        work = RUNS / "eval" / method
        arm_cache = work / "arm_rows.json"
        if arm_cache.exists():
            print(f"[eval skip] {method}", flush=True)
            rows.extend(json.loads(arm_cache.read_text()))
            continue

        for name in lengths:
            gt = Path(f"gt/{name}/gt/gt.txt")
            (work / gt).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / "runs/b0/test/all" / gt, work / gt)

        t_cfg = json.loads(json.dumps(cfg))
        t_cfg["tracker"]["track_high_thresh"] = th
        t_cfg["tracker"]["new_track_thresh"] = th
        t_cfg["weight"] = w

        for name, n, _, _ in seqs:
            tracker = CMCConditionalTracker(
                t_cfg,
                clear_iou=fast_lock["clear_iou"],
                refresh_stride=fast_lock["refresh_stride"],
                conditional=True,
                gmc=None,
            )
            tracker.policy_name = assoc_lock["policy"]
            warps = np.load(warp_dir / f"{name}.npy")
            with np.load(cache_dir / f"{name}.npz", allow_pickle=False) as z:
                dets, vecs, offs = z["boxes"], z["vectors"], z["offsets"]
            dest = work / "trackers" / "P3" / "data" / f"{name}.txt"
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("w") as stream:
                for i in range(n):
                    det = dets[offs[i]:offs[i + 1]]
                    feat = vecs[offs[i]:offs[i + 1]]
                    tracker.features = feat
                    tracker.current_warp = warps[i]
                    for x, y, r, b, tid, score, *_ in tracker.update(Boxes(det, (1, 1)), None):
                        stream.write(
                            f"{i + 1},{int(tid)},{x:.4f},{y:.4f},{r - x:.4f},{b - y:.4f},{score:.6f},-1,-1,-1\n"
                        )

        arm_rows = [
            dict(dataset="MOT17", model=model_name, precision="trt_fp16", method=method, **r)
            for r in evaluate(work, lengths, "P3", benchmark="MOT17")
        ]
        arm_cache.write_text(json.dumps(arm_rows, indent=2), encoding="utf-8")
        comb = [r for r in arm_rows if r["sequence"] == "COMBINED_SEQ"][0]
        print(
            f"[eval done] {method} | HOTA={comb['HOTA']} IDF1={comb['IDF1']} MOTA={comb['MOTA']} IDSW={comb['IDSW']}",
            flush=True,
        )
        rows.extend(arm_rows)

    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "mot17_metrics.csv", rows)
    print(f"Saved {OUT / 'mot17_metrics.csv'}", flush=True)
    return rows


def bench_worker(arm_name, repeat):
    arm_map = {a[0]: a for a in ARMS}
    _, model_name, backend, tracker_kind = arm_map[arm_name]
    cfg, assoc_lock, fast_lock, exp_c, exp_d = load_locks()
    downscale = exp_d["downscale"]
    pred_opts = {k: cfg[k] for k in ("conf", "iou", "classes", "max_det")}

    is_trt = backend == "engine"
    is_b0 = tracker_kind == "b0cmc"
    model_path = MODELS[model_name]["engine" if is_trt else "pt"]
    detector = YOLO(str(model_path), task="detect") if is_trt else YOLO(str(model_path))
    encoder = None if is_b0 else FastEncoder("cuda:0", precision="fp16", use_cuda_graph=True)

    if is_b0:
        th = exp_c["B0"]["track_high_thresh"]
    else:
        th = exp_c["P3_fastcond"]["track_high_thresh"]
        w = exp_c["P3_fastcond"]["weight"]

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

        state = {"image": None, "boxes": None, "osnet_ms": 0.0, "cmc_ms": 0.0}
        timed_gmc = TimedGMC(GMC(method="sparseOptFlow", downscale=downscale), state)

        if is_b0:
            t_args = dict(cfg["tracker"], track_high_thresh=th, new_track_thresh=th)
            tracker = CMCByteTracker(t_args, gmc=timed_gmc)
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
                state["osnet_ms"] += 1000.0 * (perf_counter() - t0)
                return out

            tracker = CMCConditionalTracker(
                t_cfg,
                clear_iou=fast_lock["clear_iou"],
                refresh_stride=fast_lock["refresh_stride"],
                conditional=True,
                extract_fn=extract_fn,
                gmc=timed_gmc,
            )
            tracker.policy_name = assoc_lock["policy"]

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
            pred = detector.predict(image, imgsz=960, device=0, verbose=False, **pred_opts)[0]
            boxes = pred.boxes.cpu().numpy()
            sync()
            detected = perf_counter()

            state["image"] = image
            state["boxes"] = boxes
            state["osnet_ms"] = 0.0
            state["cmc_ms"] = 0.0
            tracks = tracker.update(boxes, image)
            done = perf_counter()

            osnet_ms = state["osnet_ms"]
            cmc_ms = state["cmc_ms"]
            tracking_ms = 1000.0 * (done - detected) - osnet_ms - cmc_ms

            if i >= warmup:
                rows.append(
                    dict(
                        method=arm_name,
                        repeat=repeat,
                        sequence=name,
                        frame=frame,
                        decode_ms=1000.0 * (decoded - start),
                        yolo_ms=1000.0 * (detected - decoded),
                        cmc_ms=cmc_ms,
                        osnet_ms=osnet_ms,
                        tracking_ms=tracking_ms,
                        total_ms=1000.0 * (done - start),
                        detections=len(boxes),
                        tracks=len(tracks),
                        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                    )
                )
        print(f"[bench] {arm_name} r{repeat} {name}", flush=True)

    perf_dir = OUT / "performance"
    perf_dir.mkdir(parents=True, exist_ok=True)
    out_csv = perf_dir / f"{arm_name}_{repeat}.csv"
    with out_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run_benchmark_suite():
    perf_dir = OUT / "performance"
    perf_dir.mkdir(parents=True, exist_ok=True)
    arm_names = [a[0] for a in ARMS]
    for repeat in (1, 2, 3):
        ordered = list(reversed(arm_names)) if repeat == 2 else list(arm_names)
        for arm_name in ordered:
            dest = perf_dir / f"{arm_name}_{repeat}.csv"
            if dest.exists() and sum(1 for _ in dest.open()) == 241:
                print(f"[bench skip] {arm_name} r{repeat}", flush=True)
                continue
            subprocess.run(
                [sys.executable, "-u", __file__, "--bench-worker", arm_name, "--repeat", str(repeat)],
                check=True,
            )

    summary = []
    for arm_name in arm_names:
        repeats = [list(csv.DictReader((perf_dir / f"{arm_name}_{r}.csv").open(newline=""))) for r in (1, 2, 3)]
        rows = sum(repeats, [])
        lat = [float(r["total_ms"]) for r in rows]
        rfps = [1000.0 / np.mean([float(r["total_ms"]) for r in run]) for run in repeats]
        summary.append(
            {
                "method": arm_name,
                "frames": len(rows),
                "fps": round(1000.0 / np.mean(lat), 3),
                "fps_min": round(min(rfps), 3),
                "fps_max": round(max(rfps), 3),
                "mean_ms": round(np.mean(lat), 3),
                "p50_ms": round(np.median(lat), 3),
                "p95_ms": round(np.percentile(lat, 95), 3),
                "decode_ms": round(np.mean([float(r["decode_ms"]) for r in rows]), 3),
                "yolo_ms": round(np.mean([float(r["yolo_ms"]) for r in rows]), 3),
                "cmc_ms": round(np.mean([float(r["cmc_ms"]) for r in rows]), 3),
                "osnet_ms": round(np.mean([float(r["osnet_ms"]) for r in rows]), 3),
                "tracking_ms": round(np.mean([float(r["tracking_ms"]) for r in rows]), 3),
                "peak_allocated_mib": round(max(float(r["peak_allocated_mib"]) for r in rows), 2),
                "peak_reserved_mib": round(max(float(r["peak_reserved_mib"]) for r in rows), 2),
            }
        )
    write(perf_dir / "summary.csv", summary)

    metrics = {}
    metrics_path = OUT / "mot17_metrics.csv"
    if metrics_path.exists():
        for r in csv.DictReader(metrics_path.open(newline="")):
            if r["sequence"] == "COMBINED_SEQ":
                metrics[r["method"]] = r

    payload = {
        "engines": json.loads((OUT / "engines.json").read_text()) if (OUT / "engines.json").exists() else {},
        "mot17_combined": metrics,
        "performance": summary,
    }
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {perf_dir / 'summary.csv'} and {OUT / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--force-export", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--bench-only", action="store_true")
    parser.add_argument("--bench-worker", default=None)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()

    if args.bench_worker:
        bench_worker(args.bench_worker, args.repeat)
        return

    if args.export_only:
        export_engines(force=args.force_export)
        return

    if not args.bench_only and not args.eval_only:
        export_engines(force=args.force_export)
        eval_trt_mot17()
        run_benchmark_suite()
    elif args.eval_only:
        export_engines(force=args.force_export)
        eval_trt_mot17()
    elif args.bench_only:
        run_benchmark_suite()


if __name__ == "__main__":
    main()
