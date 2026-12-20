"""Exp J (#1): Rectangular TensorRT FP16 engines (544x960, 736x1280) vs square 960x960 & PyTorch."""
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

from detector_modes import sequences
from eval_b0 import evaluate
from exp_h_acc import EnhancedCMCConditionalTracker, load_locks
from fast_reid import FastEncoder
from optimize import write
from run_b1 import ROOT, Boxes, digest

M_DIR = ROOT / "runs/detect/ch_mot17_yolo11m_960/weights"
M_PT = M_DIR / "best.pt"
M_SQ = M_DIR / "best.engine"
M_SQ_BAK = M_DIR / "best_960x960.engine"
M_544 = M_DIR / "best_544x960.engine"
M_736 = M_DIR / "best_736x1280.engine"

RUNS = ROOT / "runs/exp_j_rect_trt"
OUT = ROOT / "results/exp_j_rect_trt"

BENCH_ARMS = (
    ("pt_960", M_PT, "pt", 960),
    ("trt_960x960", M_SQ_BAK, "engine", 960),
    ("trt_544x960", M_544, "engine", (544, 960)),
    ("pt_1280", M_PT, "pt", 1280),
    ("trt_736x1280", M_736, "engine", (736, 1280)),
)


def export_rect_engines():
    OUT.mkdir(parents=True, exist_ok=True)
    if M_SQ.is_file() and not M_SQ_BAK.is_file():
        shutil.copy2(M_SQ, M_SQ_BAK)
        print(f"[backup] {M_SQ.name} -> {M_SQ_BAK.name}", flush=True)

    meta = {}
    for tag, dst, imgsz in (("544x960", M_544, (544, 960)), ("736x1280", M_736, (736, 1280))):
        if not dst.is_file():
            print(f"[export] yolo11m rect {tag} imgsz={imgsz}...", flush=True)
            t0 = perf_counter()
            model = YOLO(str(M_PT))
            exported = Path(str(model.export(
                format="engine", imgsz=list(imgsz), half=True, device=0, workspace=4, simplify=True
            )))
            dt = perf_counter() - t0
            print(f"[export] {tag} done in {dt:.1f}s -> {exported}", flush=True)
            if exported.resolve() != dst.resolve():
                shutil.copy2(exported, dst)
            del model
            torch.cuda.empty_cache()
        else:
            print(f"[export] skip {tag} (exists: {dst.name})", flush=True)

        # Dummy verify at exact (H, W)
        det = YOLO(str(dst), task="detect")
        dummy = np.zeros((imgsz[0], imgsz[1], 3), dtype=np.uint8)
        res = det.predict(dummy, imgsz=imgsz, device=0, verbose=False)
        _ = res[0].boxes.cpu().numpy()
        torch.cuda.synchronize()
        meta[tag] = {
            "engine_path": str(dst.relative_to(ROOT)),
            "imgsz": list(imgsz),
            "engine_mb": round(dst.stat().st_size / 2**20, 2),
            "engine_sha256": digest(dst),
            "dummy_verify": "ok",
        }
        print(f"[verify] {tag} OK ({meta[tag]['engine_mb']} MiB)", flush=True)
        del det
        torch.cuda.empty_cache()

    # Restore original square best.engine if it was overwritten by export
    if M_SQ_BAK.is_file():
        shutil.copy2(M_SQ_BAK, M_SQ)
        print(f"[restore] restored {M_SQ.name} from {M_SQ_BAK.name}", flush=True)

    (OUT / "engines.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def eval_parity():
    cfg, assoc_lock, fast_lock, exp_c, exp_d = load_locks()
    p3 = exp_c["P3_fastcond"]
    th, w = p3["track_high_thresh"], p3["weight"]
    downscale = exp_d["downscale"]
    pred_opts = {k: cfg[k] for k in ("conf", "iou", "classes", "max_det")}
    seqs = sequences("MOT17")
    lengths = {name: n for name, n, _, _ in seqs}

    rows = []
    for tag, eng, imgsz in (("trt_544x960", M_544, (544, 960)), ("trt_736x1280", M_736, (736, 1280))):
        cache_dir = RUNS / "cache" / tag
        warp_dir = RUNS / "warps" / f"{tag}_d{downscale}"
        cache_dir.mkdir(parents=True, exist_ok=True)
        warp_dir.mkdir(parents=True, exist_ok=True)
        flag = cache_dir / "ready.json"
        if not flag.exists():
            detector = YOLO(str(eng), task="detect")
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
                    img = cv2.imread(str(images / f"{first + i:06d}.jpg"))
                    det = detector.predict(img, imgsz=imgsz, device=0, verbose=False, **pred_opts)[0].boxes.cpu().numpy().data.copy()
                    boxes_list.append(det)
                    feats_list.append(encoder(img, Boxes(det, img.shape[:2]), 0.25))
                    high = det[det[:, 4] >= th][:, :4] if len(det) else np.empty((0, 4), np.float32)
                    try:
                        warps[i] = gmc.apply(img, high)
                    except Exception:
                        warps[i] = np.eye(2, 3, dtype=np.float32)
                tmp = npz_path.with_suffix(".tmp.npz")
                np.savez(tmp, boxes=np.concatenate(boxes_list), vectors=np.concatenate(feats_list),
                         offsets=np.cumsum([0] + [len(b) for b in boxes_list]))
                tmp.replace(npz_path)
                tmp_w = warp_path.with_suffix(".tmp.npy")
                np.save(tmp_w, warps)
                tmp_w.replace(warp_path)
                print(f"[eval cache] {tag} {name} ({n})", flush=True)
            flag.write_text(json.dumps({"engine_sha256": digest(eng)}), encoding="utf-8")
            del detector, encoder
            torch.cuda.empty_cache()

        for suffix, trk_kw in (("p3cd", {}), ("d35_nsa", {"density_switch": 35, "nsa_kalman": True})):
            method = f"{tag}_{suffix}"
            work = RUNS / "eval" / method
            arm_cache = work / "arm_rows.json"
            if arm_cache.exists():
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
                tracker = EnhancedCMCConditionalTracker(
                    t_cfg, clear_iou=fast_lock["clear_iou"], refresh_stride=fast_lock["refresh_stride"],
                    conditional=True, gmc=None, base_th=th, base_w=w, dense_th=0.25, dense_w=0.25, **trk_kw
                )
                tracker.policy_name = assoc_lock["policy"]
                warps = np.load(warp_dir / f"{name}.npy")
                with np.load(cache_dir / f"{name}.npz", allow_pickle=False) as z:
                    dets, vecs, offs = z["boxes"], z["vectors"], z["offsets"]
                dest = work / "trackers/P3/data" / f"{name}.txt"
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("w") as stream:
                    for i in range(n):
                        tracker.features = vecs[offs[i]:offs[i + 1]]
                        tracker.current_warp = warps[i]
                        for x, y, r, b, tid, score, *_ in tracker.update(Boxes(dets[offs[i]:offs[i + 1]], (1, 1)), None):
                            stream.write(f"{i + 1},{int(tid)},{x:.4f},{y:.4f},{r - x:.4f},{b - y:.4f},{score:.6f},-1,-1,-1\n")

            arm_rows = [dict(dataset="MOT17", method=method, **r) for r in evaluate(work, lengths, "P3", benchmark="MOT17")]
            arm_cache.write_text(json.dumps(arm_rows, indent=2), encoding="utf-8")
            comb = [r for r in arm_rows if r["sequence"] == "COMBINED_SEQ"][0]
            print(f"[eval done] {method:24s} | HOTA={comb['HOTA']:.4f} IDF1={comb['IDF1']:.4f} MOTA={comb['MOTA']:.4f} IDSW={comb['IDSW']}", flush=True)
            rows.extend(arm_rows)

    write(OUT / "mot17_metrics.csv", rows)
    return rows


def bench_worker(arm_name, repeat):
    arm_map = {a[0]: a for a in BENCH_ARMS}
    _, mpath, backend, imgsz = arm_map[arm_name]
    cfg, assoc_lock, fast_lock, exp_c, exp_d = load_locks()
    p3 = exp_c["P3_fastcond"]
    th, w = p3["track_high_thresh"], p3["weight"]
    pred_opts = {k: cfg[k] for k in ("conf", "iou", "classes", "max_det")}
    detector = YOLO(str(mpath), task="detect") if backend == "engine" else YOLO(str(mpath))
    encoder = FastEncoder("cuda:0", precision="fp16", use_cuda_graph=True)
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

        class _TGMC:
            def __init__(self, inner):
                self._i = inner
            def apply(self, frame_img, dets=None):
                t0 = perf_counter()
                out = self._i.apply(frame_img, dets)
                state["cmc_ms"] += 1000.0 * (perf_counter() - t0)
                return out

        def extract_fn(indices):
            t0 = perf_counter()
            out = encoder(state["image"], state["boxes"], th, indices=indices)
            if indices:
                sync()
            state["osnet_ms"] += 1000.0 * (perf_counter() - t0)
            return out

        t_cfg = json.loads(json.dumps(cfg))
        t_cfg["tracker"]["track_high_thresh"] = th
        t_cfg["tracker"]["new_track_thresh"] = th
        t_cfg["weight"] = w
        tracker = EnhancedCMCConditionalTracker(
            t_cfg, clear_iou=fast_lock["clear_iou"], refresh_stride=fast_lock["refresh_stride"],
            conditional=True, extract_fn=extract_fn, gmc=_TGMC(GMC(method="sparseOptFlow", downscale=exp_d["downscale"])),
            nsa_kalman=True, density_switch=35, base_th=th, base_w=w, dense_th=0.25, dense_w=0.25,
        )
        tracker.policy_name = assoc_lock["policy"]

        for i in range(warmup + frames):
            if i == warmup:
                sync()
                torch.cuda.reset_peak_memory_stats()
            frame = first + i
            t0 = perf_counter()
            image = cv2.imread(str(folder / "img1" / f"{frame:06d}.jpg"))
            t1 = perf_counter()
            pred = detector.predict(image, imgsz=imgsz, device=0, verbose=False, **pred_opts)[0]
            boxes = pred.boxes.cpu().numpy()
            sync()
            t2 = perf_counter()
            state["image"] = image
            state["boxes"] = boxes
            state["osnet_ms"] = 0.0
            state["cmc_ms"] = 0.0
            tracks = tracker.update(boxes, image)
            t3 = perf_counter()
            if i >= warmup:
                rows.append(dict(
                    method=arm_name, repeat=repeat, sequence=name, frame=frame,
                    decode_ms=1000.0 * (t1 - t0), yolo_ms=1000.0 * (t2 - t1),
                    cmc_ms=state["cmc_ms"], osnet_ms=state["osnet_ms"],
                    tracking_ms=1000.0 * (t3 - t2) - state["osnet_ms"] - state["cmc_ms"],
                    total_ms=1000.0 * (t3 - t0), detections=len(boxes), tracks=len(tracks),
                    peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                    peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                ))
        print(f"[bench] {arm_name} r{repeat} {name}", flush=True)

    perf_dir = OUT / "performance"
    perf_dir.mkdir(parents=True, exist_ok=True)
    with (perf_dir / f"{arm_name}_{repeat}.csv").open("w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=rows[0])
        wtr.writeheader()
        wtr.writerows(rows)


def run_benchmark_suite():
    perf_dir = OUT / "performance"
    perf_dir.mkdir(parents=True, exist_ok=True)
    names = [a[0] for a in BENCH_ARMS]
    for repeat in (1, 2, 3):
        order = list(reversed(names)) if repeat == 2 else list(names)
        for nm in order:
            dest = perf_dir / f"{nm}_{repeat}.csv"
            if dest.exists() and sum(1 for _ in dest.open()) == 241:
                continue
            subprocess.run([sys.executable, "-u", __file__, "--bench-worker", nm, "--repeat", str(repeat)], check=True)

    summary = []
    for nm in names:
        repeats = [list(csv.DictReader((perf_dir / f"{nm}_{r}.csv").open(newline=""))) for r in (1, 2, 3)]
        rows = sum(repeats, [])
        lat = [float(r["total_ms"]) for r in rows]
        rfps = [1000.0 / np.mean([float(r["total_ms"]) for r in run]) for run in repeats]
        summary.append(dict(
            method=nm, frames=len(rows), fps=round(1000.0 / np.mean(lat), 3),
            fps_min=round(min(rfps), 3), fps_max=round(max(rfps), 3),
            mean_ms=round(np.mean(lat), 3), p50_ms=round(np.median(lat), 3),
            p95_ms=round(np.percentile(lat, 95), 3),
            decode_ms=round(np.mean([float(r["decode_ms"]) for r in rows]), 3),
            yolo_ms=round(np.mean([float(r["yolo_ms"]) for r in rows]), 3),
            cmc_ms=round(np.mean([float(r["cmc_ms"]) for r in rows]), 3),
            osnet_ms=round(np.mean([float(r["osnet_ms"]) for r in rows]), 3),
            tracking_ms=round(np.mean([float(r["tracking_ms"]) for r in rows]), 3),
            peak_allocated_mib=round(max(float(r["peak_allocated_mib"]) for r in rows), 2),
            peak_reserved_mib=round(max(float(r["peak_reserved_mib"]) for r in rows), 2),
        ))
    write(perf_dir / "summary.csv", summary)
    metrics = {}
    mp = OUT / "mot17_metrics.csv"
    if mp.exists():
        for r in csv.DictReader(mp.open(newline="")):
            if r["sequence"] == "COMBINED_SEQ":
                metrics[r["method"]] = r
    (OUT / "summary.json").write_text(json.dumps({"mot17_combined": metrics, "performance": summary}, indent=2), encoding="utf-8")
    print(f"Saved {OUT / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-worker", default=None)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if args.bench_worker:
        bench_worker(args.bench_worker, args.repeat)
        return
    export_rect_engines()
    eval_parity()
    run_benchmark_suite()


if __name__ == "__main__":
    main()
