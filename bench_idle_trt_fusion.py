"""Controlled idle-GPU performance benchmark: PyTorch FP16 vs TensorRT FP16
for locked full-image 1280 and 2x2 small-person tile fusion.

Follows results/tile_fusion/locked.json and results/trt_fusion/protocol.json
with zero parameter changes. Each (dataset, round, arm) runs inside a fresh
isolated worker subprocess so CUDA/TensorRT/PyTorch allocators never leak across arms.
"""
import argparse
import csv
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/idle_gpu_benchmark"
WORK = ROOT / "runs/idle_gpu_benchmark"

PT_LOCK_PATH = ROOT / "results/tile_fusion/locked.json"
TRT_PROTO_PATH = ROOT / "results/trt_fusion/protocol.json"
YOLO_WEIGHTS = ROOT / "runs/detect/ch_mot17_yolo11m_960/weights/best.pt"
OSNET_WEIGHTS = ROOT / "runs/osnet/msmt17.pth"
TRT_FULL_ENGINE = ROOT / "runs/trt_fusion/engines/full/model.engine"
TRT_TILES_ENGINE = ROOT / "runs/trt_fusion/engines/tiles/model.engine"

WARMUP_FRAMES = 20
CLIP_TOTAL_FRAMES = 140
TIMED_PER_CLIP = CLIP_TOTAL_FRAMES - WARMUP_FRAMES  # 120

CLIPS = {
    "mot17_test": [
        {
            "sequence": "MOT17-02-FRCNN",
            "dir": "data/raw/MOT17/train/MOT17-02-FRCNN/img1",
            "orig_start": 301,
            "orig_end": 440,
            "warmup_frames": 20,
            "timed_orig_start": 321,
            "timed_orig_end": 440,
            "note": "1920x1080 static camera, high small-person count",
        },
        {
            "sequence": "MOT17-10-FRCNN",
            "dir": "data/raw/MOT17/train/MOT17-10-FRCNN/img1",
            "orig_start": 328,
            "orig_end": 467,
            "warmup_frames": 20,
            "timed_orig_start": 348,
            "timed_orig_end": 467,
            "note": "1920x1080 moving camera, high small-person count",
        },
    ],
    "mot20": [
        {
            "sequence": "MOT20-03",
            "dir": "data/raw/MOT20/train/MOT20-03/img1",
            "orig_start": 1,
            "orig_end": 140,
            "warmup_frames": 20,
            "timed_orig_start": 21,
            "timed_orig_end": 140,
            "note": "1173x880 high small-person density",
        },
        {
            "sequence": "MOT20-05",
            "dir": "data/raw/MOT20/train/MOT20-05/img1",
            "orig_start": 1,
            "orig_end": 140,
            "warmup_frames": 20,
            "timed_orig_start": 21,
            "timed_orig_end": 140,
            "note": "1654x1080 very dense crowd",
        },
    ],
}

ARMS = {
    "pytorch_full_1280": ("pytorch", "full_1280"),
    "pytorch_fusion": ("pytorch", "fusion_s0.45_iou0.50"),
    "tensorrt_full_1280": ("tensorrt", "full_1280"),
    "tensorrt_fusion": ("tensorrt", "fusion_s0.45_iou0.50"),
}

ROTATED_SCHEDULE = [
    ["pytorch_full_1280", "pytorch_fusion", "tensorrt_full_1280", "tensorrt_fusion"],
    ["pytorch_fusion", "tensorrt_full_1280", "tensorrt_fusion", "pytorch_full_1280"],
    ["tensorrt_full_1280", "tensorrt_fusion", "pytorch_full_1280", "pytorch_fusion"],
]


def file_sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_configs_and_hashes():
    pt_lock = json.loads(PT_LOCK_PATH.read_text(encoding="utf-8"))
    trt_proto = json.loads(TRT_PROTO_PATH.read_text(encoding="utf-8"))

    shared_keys = (
        "weights_sha256",
        "osnet_sha256",
        "precision",
        "tracker",
        "policy",
        "reid_weight",
        "reid_alpha",
        "gmc_downscale",
        "fast_reid",
        "detector",
        "small_height",
        "warmup",
        "tile_mode",
        "gate",
    )
    for k in shared_keys:
        if pt_lock[k] != trt_proto[k]:
            raise ValueError(f"Mismatch between locked.json and protocol.json for {k}: {pt_lock[k]} vs {trt_proto[k]}")

    hashes = {
        "yolo_weights": file_sha256(YOLO_WEIGHTS),
        "osnet_weights": file_sha256(OSNET_WEIGHTS),
        "trt_full_engine": file_sha256(TRT_FULL_ENGINE),
        "trt_tiles_engine": file_sha256(TRT_TILES_ENGINE),
        "fusion_lock_json": file_sha256(PT_LOCK_PATH),
        "trt_protocol_json": file_sha256(TRT_PROTO_PATH),
    }
    if hashes["yolo_weights"] != pt_lock["weights_sha256"]:
        raise ValueError(f"YOLO weights SHA mismatch: {hashes['yolo_weights']} != {pt_lock['weights_sha256']}")
    if hashes["osnet_weights"] != pt_lock["osnet_sha256"]:
        raise ValueError(f"OSNet weights SHA mismatch: {hashes['osnet_weights']} != {pt_lock['osnet_sha256']}")
    if hashes["trt_full_engine"] != trt_proto["engines"]["full"]:
        raise ValueError(f"TRT full engine SHA mismatch: {hashes['trt_full_engine']} != {trt_proto['engines']['full']}")
    if hashes["trt_tiles_engine"] != trt_proto["engines"]["tiles"]:
        raise ValueError(f"TRT tiles engine SHA mismatch: {hashes['trt_tiles_engine']} != {trt_proto['engines']['tiles']}")

    # Verify all clip frames exist on disk
    for ds, clip_list in CLIPS.items():
        for c in clip_list:
            img_dir = ROOT / c["dir"]
            for fr in range(c["orig_start"], c["orig_end"] + 1):
                p = img_dir / f"{fr:06d}.jpg"
                if not p.is_file():
                    raise FileNotFoundError(f"Missing frame for {ds}/{c['sequence']}: {p}")

    return pt_lock, trt_proto, hashes


def run_alignment_check_worker(out_json: Path):
    import cv2
    import torch
    from ultralytics import YOLO
    from eval_tiles import FULL, Mode, grid

    torch.set_num_threads(1)
    cv2.setNumThreads(2)

    pt_lock = json.loads(PT_LOCK_PATH.read_text(encoding="utf-8"))
    tile_mode = Mode(**pt_lock["tile_mode"])
    options = pt_lock["detector"]

    pt_model = YOLO(str(YOLO_WEIGHTS))
    trt_full = YOLO(str(TRT_FULL_ENGINE), task="detect")
    trt_tiles = YOLO(str(TRT_TILES_ENGINE), task="detect")

    rows = []
    for ds, clip_list in CLIPS.items():
        for c in clip_list:
            img_path = ROOT / c["dir"] / f"{c['orig_start']:06d}.jpg"
            image = cv2.imread(str(img_path))
            if image is None:
                raise FileNotFoundError(img_path)
            h, w = image.shape[:2]
            regions = grid(w, h, tile_mode)
            crops = [image[y:b, x:r] for x, y, r, b in regions]
            for kind, trt_m, src, imgsz in (
                ("full", trt_full, image, FULL.imgsz),
                ("tiles", trt_tiles, crops, tile_mode.imgsz),
            ):
                pt_res = pt_model.predict(src, imgsz=imgsz, rect=True, device=0, half=True, verbose=False, **options)
                trt_res = trt_m.predict(src, imgsz=imgsz, rect=True, device=0, verbose=False, **options)
                imgs = src if isinstance(src, list) else [src]
                pt_shapes = [list(x.shape) for x in pt_model.predictor.pre_transform(imgs)]
                trt_shapes = [list(x.shape) for x in trt_m.predictor.pre_transform(imgs)]
                if pt_shapes != trt_shapes or len(pt_res) != len(imgs) or len(trt_res) != len(imgs):
                    raise RuntimeError(
                        f"Alignment mismatch on {ds}/{c['sequence']}/{kind}: "
                        f"pt_shapes={pt_shapes} trt_shapes={trt_shapes} "
                        f"pt_len={len(pt_res)} trt_len={len(trt_res)}"
                    )
                rows.append({
                    "dataset": ds,
                    "sequence": c["sequence"],
                    "orig_frame": c["orig_start"],
                    "orig_hw": [h, w],
                    "kind": kind,
                    "batch": len(imgs),
                    "letterbox_hwc": pt_shapes[0],
                    "pt_trt_match": True,
                    "pt_det_count": sum(len(r.boxes) for r in pt_res),
                    "trt_det_count": sum(len(r.boxes) for r in trt_res),
                })

    out_json.write_text(
        json.dumps({"aligned": True, "rows": rows, "torch": str(torch.__version__), "device": torch.cuda.get_device_name()}, indent=2),
        encoding="utf-8",
    )


def run_benchmark_worker(dataset: str, arm: str, out_json: Path):
    import cv2
    import torch
    from ultralytics import YOLO
    from ultralytics.trackers.utils.gmc import GMC

    from eval_tile_fusion import CONTAINMENT, Gate, supplement
    from eval_tiles import FULL, Mode, grid, stitch
    from exp_d_cmc import CMCConditionalTracker
    from fast_reid import FastEncoder
    from run_b1 import Boxes

    torch.set_num_threads(1)
    cv2.setNumThreads(2)

    pt_lock = json.loads(PT_LOCK_PATH.read_text(encoding="utf-8"))
    backend, _ = ARMS[arm]
    use_fusion = arm.endswith("_fusion")
    tile_mode = Mode(**pt_lock["tile_mode"])
    gate = Gate(**pt_lock["gate"])
    if pt_lock["contained_fraction"] != CONTAINMENT:
        raise ValueError("Unexpected containment fraction")
    options = pt_lock["detector"]
    threshold = pt_lock["tracker"]["track_high_thresh"]

    cfg = {
        "tracker": dict(pt_lock["tracker"]),
        "weight": pt_lock["reid_weight"],
        "alpha": pt_lock["reid_alpha"],
    }
    fast_cfg = pt_lock["fast_reid"]
    gmc_downscale = pt_lock["gmc_downscale"]

    if backend == "pytorch":
        full_model = YOLO(str(YOLO_WEIGHTS))
        tile_model = full_model if use_fusion else None
    else:
        full_model = YOLO(str(TRT_FULL_ENGINE), task="detect")
        tile_model = YOLO(str(TRT_TILES_ENGINE), task="detect") if use_fusion else None

    encoder = FastEncoder("cuda:0", precision="fp16", use_cuda_graph=True)

    def detect_frame(image):
        if backend == "pytorch":
            full = full_model.predict(
                image, imgsz=FULL.imgsz, rect=True, device=0, half=True, verbose=False, **options
            )[0].boxes.cpu().numpy().data
            if not use_fusion or len(full) >= options["max_det"]:
                return full
            h, w = image.shape[:2]
            regions = grid(w, h, tile_mode)
            crops = [image[y:b, x:r] for x, y, r, b in regions]
            preds = tile_model.predict(
                crops, imgsz=tile_mode.imgsz, rect=True, device=0, half=True, verbose=False, **options
            )
            tiled = stitch([r.boxes.cpu().numpy().data for r in preds], regions, w, h, options["max_det"])
            return supplement(full, tiled, gate, options["max_det"])
        else:
            full = full_model.predict(
                image, imgsz=FULL.imgsz, rect=True, device=0, verbose=False, **options
            )[0].boxes.cpu().numpy().data
            if not use_fusion or len(full) >= options["max_det"]:
                return full
            h, w = image.shape[:2]
            regions = grid(w, h, tile_mode)
            crops = [image[y:b, x:r] for x, y, r, b in regions]
            preds = tile_model.predict(
                crops, imgsz=tile_mode.imgsz, rect=True, device=0, verbose=False, **options
            )
            tiled = stitch([r.boxes.cpu().numpy().data for r in preds], regions, w, h, options["max_det"])
            return supplement(full, tiled, gate, options["max_det"])

    all_timings = []
    clip_stats = []
    peak_alloc = 0.0
    peak_reserved = 0.0

    for c in CLIPS[dataset]:
        img_dir = ROOT / c["dir"]
        start_f = c["orig_start"]
        end_f = c["orig_end"]
        warmup = c["warmup_frames"]
        total_f = end_f - start_f + 1

        image = None
        boxes = None
        tracker = CMCConditionalTracker(
            cfg,
            clear_iou=fast_cfg["clear_iou"],
            refresh_stride=fast_cfg["refresh_stride"],
            conditional=True,
            gmc=GMC(method="sparseOptFlow", downscale=gmc_downscale),
            extract_fn=lambda indices: encoder(image, boxes, threshold, indices),
        )
        tracker.policy_name = pt_lock["policy"]

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        timings = []

        for i in range(total_f):
            if i == warmup:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            path = img_dir / f"{start_f + i:06d}.jpg"
            started = perf_counter()
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(path)
            decoded = perf_counter()
            det = detect_frame(image)
            torch.cuda.synchronize()
            detected = perf_counter()
            boxes = Boxes(det, image.shape[:2])
            _ = tracker.update(boxes, image)
            torch.cuda.synchronize()
            ended = perf_counter()
            if i >= warmup:
                timings.append((detected - decoded, ended - started))

        c_alloc = torch.cuda.max_memory_allocated() / (1024 ** 2)
        c_reserved = torch.cuda.max_memory_reserved() / (1024 ** 2)
        peak_alloc = max(peak_alloc, c_alloc)
        peak_reserved = max(peak_reserved, c_reserved)
        arr = np.asarray(timings, dtype=np.float64)
        all_timings.append(arr)
        clip_stats.append({
            "sequence": c["sequence"],
            "total_frames": total_f,
            "warmup_frames": warmup,
            "timed_frames": len(arr),
            "fps": float(1.0 / arr[:, 1].mean()),
            "p95_ms": float(1000.0 * np.percentile(arr[:, 1], 95)),
            "detector_fps": float(1.0 / arr[:, 0].mean()),
            "torch_peak_alloc_mib": round(c_alloc, 3),
            "torch_peak_reserved_mib": round(c_reserved, 3),
        })

    combined = np.concatenate(all_timings, axis=0)
    result = {
        "dataset": dataset,
        "arm": arm,
        "backend": backend,
        "mode": ARMS[arm][1],
        "total_frames": sum(cs["total_frames"] for cs in clip_stats),
        "warmup_frames": sum(cs["warmup_frames"] for cs in clip_stats),
        "timed_frames": int(len(combined)),
        "fps": round(float(1.0 / combined[:, 1].mean()), 4),
        "mean_ms": round(float(1000.0 * combined[:, 1].mean()), 4),
        "p95_ms": round(float(1000.0 * np.percentile(combined[:, 1], 95)), 4),
        "detector_fps": round(float(1.0 / combined[:, 0].mean()), 4),
        "torch_peak_alloc_mib": round(peak_alloc, 3),
        "torch_peak_reserved_mib": round(peak_reserved, 3),
        "clips": clip_stats,
    }
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")


def query_gpu():
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-gpu=memory.used,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    ).strip()
    mem_s, util_s, temp_s = [x.strip() for x in out.split(",")]
    return int(mem_s), int(util_s), int(temp_s)


def wait_for_idle(max_wait_s=60, cooldown_s=4):
    consecutive = 0
    deadline = time.time() + max_wait_s
    last = query_gpu()
    while time.time() < deadline:
        mem, util, temp = query_gpu()
        last = (mem, util, temp)
        if util <= 15 and mem <= 2500:
            consecutive += 1
            if consecutive >= 3:
                break
        else:
            consecutive = 0
        time.sleep(1.0)
    time.sleep(cooldown_s)
    return query_gpu(), last


def parse_smi_log(path: Path):
    mems, utils, temps = [], [], []
    if not path.exists():
        return None, None, None, 0
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 3:
            try:
                mems.append(int(parts[0]))
                utils.append(int(parts[1]))
                temps.append(int(parts[2]))
            except ValueError:
                continue
    if not mems:
        return None, None, None, 0
    return max(mems), max(utils), max(temps), len(mems)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None):
    if not rows:
        return
    cols = fieldnames or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def load_accuracy_lookup():
    lookup = {}
    pairs = [
        ("pytorch", ROOT / "results/tile_fusion/recall_performance.csv", ROOT / "results/tile_fusion/trackeval.csv"),
        ("tensorrt", ROOT / "results/trt_fusion/recall_performance.csv", ROOT / "results/trt_fusion/trackeval.csv"),
    ]
    for backend, rp_path, te_path in pairs:
        with rp_path.open(newline="", encoding="utf-8") as f:
            rp_rows = list(csv.DictReader(f))
        with te_path.open(newline="", encoding="utf-8") as f:
            te_rows = list(csv.DictReader(f))
        te_map = {(r["split"], r["mode"]): r for r in te_rows if r["sequence"] == "COMBINED_SEQ"}
        for r in rp_rows:
            if r["sequence"] != "COMBINED_SEQ":
                continue
            ds = "mot17_test" if r["split"] == "test" else "mot20"
            te = te_map[(r["split"], r["mode"])]
            lookup[(ds, backend, r["mode"])] = {
                "full_frames": int(r["frames"]),
                "small_gt": int(r["small_gt"]),
                "small_matched": int(r["small_matched"]),
                "small_recall_pct": round(float(r["small_recall_pct"]), 4),
                "HOTA": round(float(te["HOTA"]), 4),
                "IDF1": round(float(te["IDF1"]), 4),
                "MOTA": round(float(te["MOTA"]), 4),
                "IDSW": int(te["IDSW"]),
            }
    return lookup


def build_summary(all_runs: list[dict]):
    acc_lookup = load_accuracy_lookup()
    rows = []
    for ds in ("mot17_test", "mot20"):
        for arm in ("pytorch_full_1280", "pytorch_fusion", "tensorrt_full_1280", "tensorrt_fusion"):
            backend, mode = ARMS[arm]
            valid = [r for r in all_runs if r["dataset"] == ds and r["arm"] == arm and r["valid"]]
            valid.sort(key=lambda r: (r["round"], r["run_index"]))
            if len(valid) != 3:
                raise RuntimeError(f"Expected 3 valid runs for {ds}/{arm}, got {len(valid)}")
            fps = [r["fps"] for r in valid]
            p95 = [r["p95_ms"] for r in valid]
            det_fps = [r["detector_fps"] for r in valid]
            base_v = [r["baseline_device_used_mib"] for r in valid]
            peak_v = [r["peak_device_used_mib"] for r in valid]
            delta_v = [r["device_delta_mib"] for r in valid]
            t_alloc = [r["torch_peak_alloc_mib"] for r in valid]
            t_res = [r["torch_peak_reserved_mib"] for r in valid]
            acc = acc_lookup[(ds, backend, mode)]
            rows.append({
                "dataset": ds,
                "arm": arm,
                "backend": backend,
                "mode": mode,
                "valid_runs": len(valid),
                "fps_r1": fps[0],
                "fps_r2": fps[1],
                "fps_r3": fps[2],
                "fps_median": round(statistics.median(fps), 4),
                "fps_min": round(min(fps), 4),
                "fps_max": round(max(fps), 4),
                "p95_ms_r1": p95[0],
                "p95_ms_r2": p95[1],
                "p95_ms_r3": p95[2],
                "p95_ms_median": round(statistics.median(p95), 4),
                "p95_ms_min": round(min(p95), 4),
                "p95_ms_max": round(max(p95), 4),
                "det_fps_median": round(statistics.median(det_fps), 4),
                "baseline_device_mib_median": round(statistics.median(base_v), 1),
                "baseline_device_mib_min": min(base_v),
                "baseline_device_mib_max": max(base_v),
                "peak_device_mib_r1": peak_v[0],
                "peak_device_mib_r2": peak_v[1],
                "peak_device_mib_r3": peak_v[2],
                "peak_device_mib_median": round(statistics.median(peak_v), 1),
                "peak_device_mib_min": min(peak_v),
                "peak_device_mib_max": max(peak_v),
                "device_delta_mib_median": round(statistics.median(delta_v), 1),
                "torch_alloc_mib_r1": t_alloc[0],
                "torch_alloc_mib_r2": t_alloc[1],
                "torch_alloc_mib_r3": t_alloc[2],
                "torch_alloc_mib_median": round(statistics.median(t_alloc), 3),
                "torch_reserved_mib_r1": t_res[0],
                "torch_reserved_mib_r2": t_res[1],
                "torch_reserved_mib_r3": t_res[2],
                "torch_reserved_mib_median": round(statistics.median(t_res), 3),
                **acc,
            })
    return rows


def run_orchestrator():
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)

    print("[preflight] Verifying locked configs, hashes, and clip frames...", flush=True)
    pt_lock, trt_proto, hashes = verify_configs_and_hashes()

    print("[preflight] Checking PyTorch vs TensorRT letterbox/batch alignment...", flush=True)
    with tempfile.TemporaryDirectory() as td:
        align_json = Path(td) / "align.json"
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--align-worker", "--out-json", str(align_json)],
            check=True,
        )
        alignment = json.loads(align_json.read_text(encoding="utf-8"))

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "device": alignment["device"],
        "torch": alignment["torch"],
        "tensorrt": trt_proto["tensorrt"],
        "timing_scope": (
            "End-to-end per frame: cv2.imread(JPEG) -> detector inference (full 1280 or full 1280 + 2x2 768 tile fusion) "
            "-> torch.cuda.synchronize -> OSNet FastEncoder (FP16 CUDA Graph, conditional) + GMC(sparseOptFlow, d4) + P3 update "
            "-> torch.cuda.synchronize. File writing, GT matching, and TrackEval are excluded. Warmup frames excluded."
        ),
        "memory_notes": {
            "device_wide_nvidia_smi": "Samples total GPU memory.used across ALL processes (desktop GUI, TensorRT engines/buffers, PyTorch, CUDA context) every 100 ms.",
            "pytorch_allocator": "torch.cuda.max_memory_allocated / max_memory_reserved measured after warmup reset; covers ONLY PyTorch-managed memory and excludes TensorRT-owned buffers.",
        },
        "warmup_frames_per_clip": WARMUP_FRAMES,
        "timed_frames_per_clip": TIMED_PER_CLIP,
        "total_timed_frames_per_run": TIMED_PER_CLIP * 2,
        "hashes": hashes,
        "locked_settings": {
            "full_imgsz": 1280,
            "tile_mode": pt_lock["tile_mode"],
            "gate": pt_lock["gate"],
            "contained_fraction": pt_lock["contained_fraction"],
            "small_height": pt_lock["small_height"],
            "detector": pt_lock["detector"],
            "tracker": pt_lock["tracker"],
            "policy": pt_lock["policy"],
            "reid_weight": pt_lock["reid_weight"],
            "reid_alpha": pt_lock["reid_alpha"],
            "gmc_downscale": pt_lock["gmc_downscale"],
            "fast_reid": pt_lock["fast_reid"],
        },
        "clips": CLIPS,
        "rotated_schedule": {
            f"round_{i + 1}": order for i, order in enumerate(ROTATED_SCHEDULE)
        },
        "alignment_check": alignment["rows"],
    }
    (OUT / "clips.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[preflight] Wrote results/idle_gpu_benchmark/clips.json (alignment PASSED).", flush=True)

    all_runs = []
    run_index = 0
    for dataset in ("mot17_test", "mot20"):
        for r_idx, order in enumerate(ROTATED_SCHEDULE, 1):
            for o_idx, arm in enumerate(order, 1):
                attempts = 0
                while True:
                    attempts += 1
                    run_index += 1
                    (base_mem, base_util, base_temp), _ = wait_for_idle(max_wait_s=60, cooldown_s=4)
                    smi_log = WORK / f"run_{run_index:02d}_{dataset}_r{r_idx}_{arm}.smi.csv"
                    out_json = WORK / f"run_{run_index:02d}_{dataset}_r{r_idx}_{arm}.json"
                    if smi_log.exists():
                        smi_log.unlink()

                    print(
                        f"[{run_index:02d}] {dataset} R{r_idx}.{o_idx} {arm} "
                        f"(base_vram={base_mem} MiB, util={base_util}%, temp={base_temp}C)",
                        flush=True,
                    )
                    t0 = perf_counter()
                    with smi_log.open("w", encoding="utf-8") as logf:
                        sampler = subprocess.Popen(
                            [
                                "nvidia-smi",
                                "-i",
                                "0",
                                "--query-gpu=memory.used,utilization.gpu,temperature.gpu",
                                "--format=csv,noheader,nounits",
                                "-lms",
                                "100",
                            ],
                            stdout=logf,
                            creationflags=subprocess.CREATE_NO_WINDOW,
                        )
                        try:
                            subprocess.run(
                                [
                                    sys.executable,
                                    str(Path(__file__).resolve()),
                                    "--worker",
                                    "--dataset",
                                    dataset,
                                    "--arm",
                                    arm,
                                    "--out-json",
                                    str(out_json),
                                ],
                                check=True,
                            )
                        finally:
                            sampler.terminate()
                            sampler.wait(timeout=10)
                    wall_s = round(perf_counter() - t0, 2)
                    peak_mem, peak_util, peak_temp, n_samples = parse_smi_log(smi_log)
                    wres = json.loads(out_json.read_text(encoding="utf-8"))
                    peak_mem_val = peak_mem if peak_mem is not None else -1
                    delta_mem = peak_mem_val - base_mem if peak_mem is not None else -1

                    notes = []
                    if base_mem > 2500:
                        notes.append(f"high_baseline_vram={base_mem}")
                    if base_util > 20:
                        notes.append(f"high_baseline_util={base_util}")
                    if peak_mem is not None and delta_mem > 5000:
                        notes.append(f"unexpected_vram_spike={delta_mem}")
                    valid = len(notes) == 0

                    row = {
                        "run_index": run_index,
                        "dataset": dataset,
                        "round": r_idx,
                        "order_in_round": o_idx,
                        "arm": arm,
                        "backend": wres["backend"],
                        "mode": wres["mode"],
                        "valid": valid,
                        "interference_note": ";".join(notes),
                        "total_frames": wres["total_frames"],
                        "warmup_frames": wres["warmup_frames"],
                        "timed_frames": wres["timed_frames"],
                        "fps": wres["fps"],
                        "mean_ms": wres["mean_ms"],
                        "p95_ms": wres["p95_ms"],
                        "detector_fps": wres["detector_fps"],
                        "baseline_device_used_mib": base_mem,
                        "peak_device_used_mib": peak_mem_val,
                        "device_delta_mib": delta_mem,
                        "torch_peak_alloc_mib": wres["torch_peak_alloc_mib"],
                        "torch_peak_reserved_mib": wres["torch_peak_reserved_mib"],
                        "gpu_util_before_pct": base_util,
                        "gpu_temp_before_c": base_temp,
                        "gpu_temp_peak_c": peak_temp if peak_temp is not None else -1,
                        "nvidia_smi_samples": n_samples,
                        "wall_seconds": wall_s,
                    }
                    all_runs.append(row)
                    write_csv(OUT / "runs.csv", all_runs)
                    print(
                        f"     -> FPS={row['fps']:.2f} P95={row['p95_ms']:.2f}ms "
                        f"detFPS={row['detector_fps']:.2f} devVRAM={base_mem}->{peak_mem_val} MiB "
                        f"torch={row['torch_peak_alloc_mib']:.1f}/{row['torch_peak_reserved_mib']:.1f} MiB "
                        f"valid={valid} ({wall_s:.1f}s)",
                        flush=True,
                    )
                    if valid or attempts >= 3:
                        if not valid:
                            raise RuntimeError(f"Interference persisted for {dataset}/{arm} after {attempts} attempts")
                        break

    summary_rows = build_summary(all_runs)
    write_csv(OUT / "summary.csv", summary_rows)
    print("\n[done] Wrote clips.json, runs.csv, and summary.csv under results/idle_gpu_benchmark/.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--align-worker", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--dataset", choices=list(CLIPS.keys()))
    parser.add_argument("--arm", choices=list(ARMS.keys()))
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args()

    if args.align_worker:
        run_alignment_check_worker(args.out_json)
    elif args.worker:
        run_benchmark_worker(args.dataset, args.arm, args.out_json)
    else:
        run_orchestrator()


if __name__ == "__main__":
    main()
