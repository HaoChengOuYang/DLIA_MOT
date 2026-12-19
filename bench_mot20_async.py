"""Direction 1: Idle-GPU MOT20 benchmark (sync vs Exp K async + GPU crop) and full MOT20 TrackEval.

Uses locked TRT full 1280 engine (cf5f7974...), OSNet (48df972f...), and P3 settings
from results/trt_fusion/protocol.json. Zero parameter changes.
"""
import argparse
import csv
import hashlib
import json
import shutil
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/mot20_async"
WORK = ROOT / "runs/mot20_async"
TRT_PROTO_PATH = ROOT / "results/trt_fusion/protocol.json"
TRT_FULL_ENGINE = ROOT / "runs/trt_fusion/engines/full/model.engine"
OSNET_WEIGHTS = ROOT / "runs/osnet/msmt17.pth"
TRT_SYNC_TE = ROOT / "results/trt_fusion/trackeval.csv"

MOT20_CLIPS = [
    {
        "sequence": "MOT20-03",
        "dir": "data/raw/MOT20/train/MOT20-03/img1",
        "orig_start": 1,
        "orig_end": 140,
        "warmup_frames": 20,
    },
    {
        "sequence": "MOT20-05",
        "dir": "data/raw/MOT20/train/MOT20-05/img1",
        "orig_start": 1,
        "orig_end": 140,
        "warmup_frames": 20,
    },
]

ARMS = ("trt1280_sync", "trt1280_async_gpucrop")
SCHEDULE = [
    ["trt1280_sync", "trt1280_async_gpucrop"],
    ["trt1280_async_gpucrop", "trt1280_sync"],
    ["trt1280_sync", "trt1280_async_gpucrop"],
]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_proto():
    proto = json.loads(TRT_PROTO_PATH.read_text(encoding="utf-8"))
    if file_sha256(TRT_FULL_ENGINE) != proto["engines"]["full"]:
        raise ValueError("TRT full engine SHA mismatch")
    if file_sha256(OSNET_WEIGHTS) != proto["osnet_sha256"]:
        raise ValueError("OSNet SHA mismatch")
    return proto


def build_tracker_cfg(proto):
    return {
        "tracker": dict(proto["tracker"]),
        "weight": proto["reid_weight"],
        "alpha": proto["reid_alpha"],
    }


def make_runner(arm, proto):
    import cv2
    import torch
    from ultralytics import YOLO
    from ultralytics.trackers.utils.gmc import GMC

    from exp_d_cmc import CMCConditionalTracker
    from exp_k_fast_pipe import GpuCropFastEncoder
    from fast_reid import FastEncoder

    torch.set_num_threads(1)
    cv2.setNumThreads(2)

    is_async = arm == "trt1280_async_gpucrop"
    detector = YOLO(str(TRT_FULL_ENGINE), task="detect")
    encoder = (
        GpuCropFastEncoder("cuda:0", precision="fp16", use_cuda_graph=True)
        if is_async
        else FastEncoder("cuda:0", precision="fp16", use_cuda_graph=True)
    )
    options = proto["detector"]
    threshold = proto["tracker"]["track_high_thresh"]
    fast_cfg = proto["fast_reid"]
    gmc_downscale = proto["gmc_downscale"]
    cfg = build_tracker_cfg(proto)

    return is_async, detector, encoder, options, threshold, fast_cfg, gmc_downscale, cfg, CMCConditionalTracker, GMC


def run_bench_worker(arm: str, out_json: Path):
    import cv2
    import torch
    from run_b1 import Boxes

    proto = load_proto()
    (
        is_async, detector, encoder, options, threshold, fast_cfg, gmc_downscale, cfg, TrackerCls, GMCCls
    ) = make_runner(arm, proto)
    sync = torch.cuda.synchronize

    rows = []
    peak_alloc = 0.0
    peak_reserved = 0.0
    with ThreadPoolExecutor(max_workers=2) as pool:
        for clip in MOT20_CLIPS:
            img_dir = ROOT / clip["dir"]
            start_f, end_f, warmup = clip["orig_start"], clip["orig_end"], clip["warmup_frames"]
            total_f = end_f - start_f + 1
            state = {"image": None, "boxes": None, "osnet_ms": 0.0, "cmc_ms": 0.0}

            class _TimedGMC:
                def __init__(self, inner):
                    self._inner = inner

                def apply(self, frame_img, dets=None):
                    t0 = perf_counter()
                    out = self._inner.apply(frame_img, dets)
                    state["cmc_ms"] += 1000.0 * (perf_counter() - t0)
                    return out

            def extract_fn(indices):
                t0 = perf_counter()
                out = encoder(state["image"], state["boxes"], threshold, indices=indices)
                if len(indices):
                    sync()
                state["osnet_ms"] += 1000.0 * (perf_counter() - t0)
                return out

            gmc_obj = GMCCls(method="sparseOptFlow", downscale=gmc_downscale)
            tracker = TrackerCls(
                cfg,
                clear_iou=fast_cfg["clear_iou"],
                refresh_stride=fast_cfg["refresh_stride"],
                conditional=True,
                extract_fn=extract_fn,
                gmc=None if is_async else _TimedGMC(gmc_obj),
            )
            tracker.policy_name = proto["policy"]

            next_fut = pool.submit(cv2.imread, str(img_dir / f"{start_f:06d}.jpg")) if is_async else None
            sync()
            torch.cuda.reset_peak_memory_stats()

            for i in range(total_f):
                if i == warmup:
                    sync()
                    torch.cuda.reset_peak_memory_stats()
                fr = start_f + i
                t0 = perf_counter()
                if is_async:
                    image = next_fut.result()
                    if image is None:
                        raise FileNotFoundError(img_dir / f"{fr:06d}.jpg")
                    if i + 1 < total_f:
                        next_fut = pool.submit(cv2.imread, str(img_dir / f"{fr + 1:06d}.jpg"))
                    t1 = perf_counter()
                    cmc_fut = pool.submit(gmc_obj.apply, image, np.empty((0, 4), dtype=np.float32))
                    pred = detector.predict(image, imgsz=1280, rect=True, device=0, verbose=False, **options)[0]
                    det = pred.boxes.cpu().numpy().data
                    sync()
                    t2 = perf_counter()
                    tc0 = perf_counter()
                    warp = cmc_fut.result()
                    state["cmc_ms"] = 1000.0 * (perf_counter() - tc0)
                    tracker.current_warp = warp
                else:
                    image = cv2.imread(str(img_dir / f"{fr:06d}.jpg"))
                    if image is None:
                        raise FileNotFoundError(img_dir / f"{fr:06d}.jpg")
                    t1 = perf_counter()
                    pred = detector.predict(image, imgsz=1280, rect=True, device=0, verbose=False, **options)[0]
                    det = pred.boxes.cpu().numpy().data
                    sync()
                    t2 = perf_counter()
                    state["cmc_ms"] = 0.0
                    tracker.current_warp = None

                boxes = Boxes(det, image.shape[:2])
                state["image"] = image
                state["boxes"] = boxes
                state["osnet_ms"] = 0.0
                _ = tracker.update(boxes, image)
                sync()
                t3 = perf_counter()
                if i >= warmup:
                    total_ms = 1000.0 * (t3 - t0)
                    track_ms = 1000.0 * (t3 - t2) - state["osnet_ms"] - (0.0 if is_async else state["cmc_ms"])
                    rows.append((
                        1000.0 * (t1 - t0),
                        1000.0 * (t2 - t1),
                        state["cmc_ms"],
                        state["osnet_ms"],
                        track_ms,
                        total_ms,
                    ))

            peak_alloc = max(peak_alloc, torch.cuda.max_memory_allocated() / (1024 ** 2))
            peak_reserved = max(peak_reserved, torch.cuda.max_memory_reserved() / (1024 ** 2))

    arr = np.asarray(rows, dtype=np.float64)
    result = {
        "arm": arm,
        "timed_frames": int(len(arr)),
        "fps": round(float(1000.0 / arr[:, 5].mean()), 4),
        "mean_ms": round(float(arr[:, 5].mean()), 4),
        "p50_ms": round(float(np.median(arr[:, 5])), 4),
        "p95_ms": round(float(np.percentile(arr[:, 5], 95)), 4),
        "decode_ms": round(float(arr[:, 0].mean()), 4),
        "yolo_ms": round(float(arr[:, 1].mean()), 4),
        "cmc_wait_ms": round(float(arr[:, 2].mean()), 4),
        "osnet_ms": round(float(arr[:, 3].mean()), 4),
        "tracking_ms": round(float(arr[:, 4].mean()), 4),
        "torch_peak_alloc_mib": round(peak_alloc, 3),
        "torch_peak_reserved_mib": round(peak_reserved, 3),
    }
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")


def run_full_mot20_async():
    import cv2
    import torch
    from detector_modes import sequences
    from eval_b0 import evaluate
    from optimize import write
    from run_b1 import Boxes

    proto = load_proto()
    (
        is_async, detector, encoder, options, threshold, fast_cfg, gmc_downscale, cfg, TrackerCls, GMCCls
    ) = make_runner("trt1280_async_gpucrop", proto)
    assert is_async

    work = WORK / "full_eval"
    tracks_dir = work / "trackers/P3/data"
    tracks_dir.mkdir(parents=True, exist_ok=True)
    gt_src_root = ROOT / "runs/mot20/gt"
    shutil.copytree(gt_src_root, work / "gt", dirs_exist_ok=True)

    specs = sequences("MOT20")
    lengths = {name: n for name, n, _, _ in specs}
    assert sum(lengths.values()) == 8931, f"Unexpected MOT20 total: {sum(lengths.values())}"

    sync = torch.cuda.synchronize
    with ThreadPoolExecutor(max_workers=2) as pool:
        for name, n, first, img_dir in specs:
            out_txt = tracks_dir / f"{name}.txt"
            if out_txt.is_file() and sum(1 for _ in out_txt.open()) > 0:
                print(f"[full_mot20] skip existing {name}", flush=True)
                continue
            print(f"[full_mot20] async {name} ({n} frames)", flush=True)
            state = {"image": None, "boxes": None}

            def extract_fn(indices):
                return encoder(state["image"], state["boxes"], threshold, indices=indices)

            gmc_obj = GMCCls(method="sparseOptFlow", downscale=gmc_downscale)
            tracker = TrackerCls(
                cfg,
                clear_iou=fast_cfg["clear_iou"],
                refresh_stride=fast_cfg["refresh_stride"],
                conditional=True,
                extract_fn=extract_fn,
                gmc=None,
            )
            tracker.policy_name = proto["policy"]

            t_start = perf_counter()
            next_fut = pool.submit(cv2.imread, str(img_dir / f"{first:06d}.jpg"))
            tmp_txt = out_txt.with_suffix(".tmp")
            with tmp_txt.open("w", encoding="utf-8") as stream:
                for i in range(n):
                    fr = first + i
                    image = next_fut.result()
                    if image is None:
                        raise FileNotFoundError(img_dir / f"{fr:06d}.jpg")
                    if i + 1 < n:
                        next_fut = pool.submit(cv2.imread, str(img_dir / f"{fr + 1:06d}.jpg"))
                    cmc_fut = pool.submit(gmc_obj.apply, image, np.empty((0, 4), dtype=np.float32))
                    pred = detector.predict(image, imgsz=1280, rect=True, device=0, verbose=False, **options)[0]
                    det = pred.boxes.cpu().numpy().data
                    sync()
                    tracker.current_warp = cmc_fut.result()
                    boxes = Boxes(det, image.shape[:2])
                    state["image"] = image
                    state["boxes"] = boxes
                    output = tracker.update(boxes, image)
                    for x, y, r, b, tid, score, *_ in output:
                        stream.write(f"{i + 1},{int(tid)},{x:.4f},{y:.4f},{r - x:.4f},{b - y:.4f},{score:.6f},-1,-1,-1\n")
                    if (i + 1) % 500 == 0 or (i + 1) == n:
                        el = perf_counter() - t_start
                        print(f"  {name}: {i + 1}/{n} ({(i + 1) / el:.2f} FPS)", flush=True)
            tmp_txt.replace(out_txt)

    rows = evaluate(work, lengths, "P3", "MOT20")
    with (work / "evaluation/P3/pedestrian_detailed.csv").open(newline="", encoding="utf-8") as f:
        detail = {r["seq"]: r for r in csv.DictReader(f)}

    out_rows = []
    # Load locked sync baseline from results/trt_fusion/trackeval.csv
    with TRT_SYNC_TE.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == "mot20" and r["mode"] == "full_1280":
                out_rows.append({
                    "arm": "trt1280_sync_ref",
                    "sequence": r["sequence"],
                    "frames": int(r["frames"]),
                    "HOTA": round(float(r["HOTA"]), 4),
                    "AssA": "",
                    "IDF1": round(float(r["IDF1"]), 4),
                    "MOTA": round(float(r["MOTA"]), 4),
                    "IDSW": int(r["IDSW"]),
                    "CLR_TP": int(r["CLR_TP"]),
                    "CLR_FP": int(r["CLR_FP"]),
                    "CLR_FN": int(r["CLR_FN"]),
                    "Frag": int(r["Frag"]),
                })
    for r in rows:
        key = "COMBINED" if r["sequence"] == "COMBINED_SEQ" else r["sequence"]
        out_rows.append({
            "arm": "trt1280_async_gpucrop",
            "sequence": r["sequence"],
            "frames": int(r["frames"]),
            "HOTA": r["HOTA"],
            "AssA": round(100.0 * float(detail[key]["AssA___AUC"]), 4),
            "IDF1": r["IDF1"],
            "MOTA": r["MOTA"],
            "IDSW": r["IDSW"],
            "CLR_TP": r["CLR_TP"],
            "CLR_FP": r["CLR_FP"],
            "CLR_FN": r["CLR_FN"],
            "Frag": r["Frag"],
        })
    write(OUT / "trackeval.csv", out_rows)
    print("\n=== FULL MOT20 TRACKEVAL ===")
    for r in out_rows:
        if r["sequence"] == "COMBINED_SEQ":
            print(r, flush=True)


def query_gpu():
    out = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=memory.used,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
        text=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    ).strip()
    m, u, t = [x.strip() for x in out.split(",")]
    return int(m), int(u), int(t)


def wait_for_idle(max_wait_s=60, cooldown_s=4):
    consec = 0
    deadline = time.time() + max_wait_s
    while time.time() < deadline:
        m, u, t = query_gpu()
        if u <= 15 and m <= 2500:
            consec += 1
            if consec >= 3:
                break
        else:
            consec = 0
        time.sleep(1.0)
    time.sleep(cooldown_s)
    return query_gpu()


def parse_smi(path: Path):
    mems, temps = [], []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 3:
            try:
                mems.append(int(parts[0]))
                temps.append(int(parts[2]))
            except ValueError:
                continue
    return (max(mems) if mems else -1), (max(temps) if temps else -1), len(mems)


def run_orchestrator():
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    proto = load_proto()
    print("[preflight] Verified TRT full engine & OSNet SHA-256.", flush=True)

    runs = []
    idx = 0
    for r_i, order in enumerate(SCHEDULE, 1):
        for o_i, arm in enumerate(order, 1):
            idx += 1
            base_m, base_u, base_t = wait_for_idle()
            smi_log = WORK / f"bench_{idx:02d}_r{r_i}_{arm}.smi.csv"
            out_json = WORK / f"bench_{idx:02d}_r{r_i}_{arm}.json"
            print(f"[{idx:02d}] MOT20 R{r_i}.{o_i} {arm} (base={base_m} MiB util={base_u}% temp={base_t}C)", flush=True)
            t0 = perf_counter()
            with smi_log.open("w", encoding="utf-8") as logf:
                sampler = subprocess.Popen(
                    ["nvidia-smi", "-i", "0", "--query-gpu=memory.used,utilization.gpu,temperature.gpu",
                     "--format=csv,noheader,nounits", "-lms", "100"],
                    stdout=logf,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
                try:
                    subprocess.run(
                        [sys.executable, str(Path(__file__).resolve()), "--bench-worker", "--arm", arm, "--out-json", str(out_json)],
                        check=True,
                    )
                finally:
                    sampler.terminate()
                    sampler.wait(timeout=10)
            wall_s = round(perf_counter() - t0, 2)
            peak_m, peak_t, n_smp = parse_smi(smi_log)
            wres = json.loads(out_json.read_text(encoding="utf-8"))
            row = {
                "run_index": idx,
                "round": r_i,
                "order_in_round": o_i,
                "arm": arm,
                "timed_frames": wres["timed_frames"],
                "fps": wres["fps"],
                "mean_ms": wres["mean_ms"],
                "p50_ms": wres["p50_ms"],
                "p95_ms": wres["p95_ms"],
                "decode_ms": wres["decode_ms"],
                "yolo_ms": wres["yolo_ms"],
                "cmc_wait_ms": wres["cmc_wait_ms"],
                "osnet_ms": wres["osnet_ms"],
                "tracking_ms": wres["tracking_ms"],
                "baseline_device_used_mib": base_m,
                "peak_device_used_mib": peak_m,
                "device_delta_mib": peak_m - base_m,
                "torch_peak_alloc_mib": wres["torch_peak_alloc_mib"],
                "torch_peak_reserved_mib": wres["torch_peak_reserved_mib"],
                "gpu_temp_peak_c": peak_t,
                "nvidia_smi_samples": n_smp,
                "wall_seconds": wall_s,
            }
            runs.append(row)
            with (OUT / "runs.csv").open("w", newline="", encoding="utf-8") as f:
                wtr = csv.DictWriter(f, fieldnames=list(runs[0].keys()))
                wtr.writeheader()
                wtr.writerows(runs)
            print(
                f"     -> FPS={row['fps']:.2f} P95={row['p95_ms']:.2f}ms "
                f"[dec={row['decode_ms']:.1f} yolo={row['yolo_ms']:.1f} cmc={row['cmc_wait_ms']:.1f} "
                f"osnet={row['osnet_ms']:.1f} trk={row['tracking_ms']:.1f}] "
                f"devVRAM={base_m}->{peak_m} MiB ({wall_s:.1f}s)",
                flush=True,
            )

    summary = []
    for arm in ARMS:
        sub = [r for r in runs if r["arm"] == arm]
        sub.sort(key=lambda r: r["round"])
        fps = [r["fps"] for r in sub]
        p95 = [r["p95_ms"] for r in sub]
        pv = [r["peak_device_used_mib"] for r in sub]
        bv = [r["baseline_device_used_mib"] for r in sub]
        summary.append({
            "arm": arm,
            "runs": len(sub),
            "fps_r1": fps[0], "fps_r2": fps[1], "fps_r3": fps[2],
            "fps_median": round(statistics.median(fps), 4),
            "fps_min": min(fps), "fps_max": max(fps),
            "p95_ms_r1": p95[0], "p95_ms_r2": p95[1], "p95_ms_r3": p95[2],
            "p95_ms_median": round(statistics.median(p95), 4),
            "p95_ms_min": min(p95), "p95_ms_max": max(p95),
            "decode_ms_median": round(statistics.median([r["decode_ms"] for r in sub]), 3),
            "yolo_ms_median": round(statistics.median([r["yolo_ms"] for r in sub]), 3),
            "cmc_wait_ms_median": round(statistics.median([r["cmc_wait_ms"] for r in sub]), 3),
            "osnet_ms_median": round(statistics.median([r["osnet_ms"] for r in sub]), 3),
            "tracking_ms_median": round(statistics.median([r["tracking_ms"] for r in sub]), 3),
            "baseline_device_mib_median": round(statistics.median(bv), 1),
            "peak_device_mib_r1": pv[0], "peak_device_mib_r2": pv[1], "peak_device_mib_r3": pv[2],
            "peak_device_mib_median": round(statistics.median(pv), 1),
            "peak_device_mib_min": min(pv), "peak_device_mib_max": max(pv),
            "torch_alloc_mib_median": round(statistics.median([r["torch_peak_alloc_mib"] for r in sub]), 3),
            "torch_reserved_mib_median": round(statistics.median([r["torch_peak_reserved_mib"] for r in sub]), 3),
        })
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        wtr.writeheader()
        wtr.writerows(summary)
    print("[phase1] Wrote runs.csv and summary.csv. Starting Phase 2 (full MOT20 TrackEval)...", flush=True)

    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--full-mot20"], check=True)
    print("[done] MOT20 async benchmark and full TrackEval complete.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-worker", action="store_true")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--full-mot20", action="store_true")
    args = parser.parse_args()
    if args.bench_worker:
        run_bench_worker(args.arm, args.out_json)
    elif args.full_mot20:
        run_full_mot20_async()
    else:
        run_orchestrator()


if __name__ == "__main__":
    main()
