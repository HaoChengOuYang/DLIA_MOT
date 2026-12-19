"""Exp K (#3): GPU ROI-Crop FastEncoder + Async Decode/CMC Pipeline Benchmark."""
import argparse
import configparser
import csv
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
import torchvision.ops as tv_ops
from ultralytics import YOLO
from ultralytics.trackers.utils.gmc import GMC

from exp_h_acc import EnhancedCMCConditionalTracker, load_locks
from fast_reid import FastEncoder
from optimize import write
from run_b1 import ROOT, Boxes

M_DIR = ROOT / "runs/detect/ch_mot17_yolo11m_960/weights"
ENGINES = {
    "544x960": (M_DIR / "best_544x960.engine", (544, 960)),
    "736x1280": (M_DIR / "best_736x1280.engine", (736, 1280)),
}
OUT = ROOT / "results/exp_k_fast_pipe"


class GpuCropFastEncoder(FastEncoder):
    """Uploads full frame once to GPU, uses roi_align to crop/resize on GPU, then replays CUDA Graph OSNet."""

    def _capture_graphs(self):
        # Override to capture graphs from preprocessed FP16 NCHW input directly
        pool = None
        for b in self.buckets:
            static_in = torch.zeros((b, 3, 256, 128), device=self.device, dtype=self.dtype)
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(device=self.device))
            with torch.cuda.stream(stream), torch.inference_mode():
                for _ in range(3):
                    _ = torch.nn.functional.normalize(self.model(static_in).float())
            torch.cuda.current_stream(device=self.device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool), torch.inference_mode():
                static_out = torch.nn.functional.normalize(self.model(static_in).float())
            if pool is None:
                pool = graph.pool()
            self.graphs[b] = (graph, static_in, static_out)
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def __call__(self, image, boxes, threshold, indices=None):
        features = np.zeros((len(boxes), 512), np.float32)
        if not len(boxes):
            return features
        selected = (np.flatnonzero(boxes.conf >= threshold) if indices is None
                    else np.asarray(indices, dtype=np.int64))
        if not len(selected):
            return features

        h, w = image.shape[:2]
        xyxy = np.asarray(boxes.xyxy[selected], dtype=np.float32)
        x1 = np.clip(np.floor(xyxy[:, 0]), 0, w - 1)
        y1 = np.clip(np.floor(xyxy[:, 1]), 0, h - 1)
        x2 = np.clip(np.ceil(xyxy[:, 2]), 0, w)
        y2 = np.clip(np.ceil(xyxy[:, 3]), 0, h)
        valid_mask = (x2 > x1) & (y2 > y1)
        if not np.any(valid_mask):
            return features

        valid_idx = selected[valid_mask]
        rois = np.stack([
            np.zeros(valid_mask.sum(), dtype=np.float32),
            x1[valid_mask], y1[valid_mask], x2[valid_mask], y2[valid_mask],
        ], axis=1)

        img_t = torch.from_numpy(image).to(self.device, non_blocking=False)
        img_f = img_t.flip(-1).permute(2, 0, 1).unsqueeze(0).to(torch.float32).div_(255.0)
        rois_t = torch.from_numpy(rois).to(self.device, dtype=torch.float32)
        crops = tv_ops.roi_align(img_f, rois_t, output_size=(256, 128), aligned=True)
        crops = ((crops.to(self.dtype) - self.mean) / self.std).contiguous()

        out_chunks = []
        for start in range(0, len(crops), self.max_bucket):
            chunk = crops[start:start + self.max_bucket]
            k = len(chunk)
            bucket = next(b for b in self.buckets if b >= k)
            graph, static_in, static_out = self.graphs[bucket]
            static_in[:k].copy_(chunk)
            graph.replay()
            out_chunks.append(static_out[:k].cpu().numpy())
        features[valid_idx] = np.concatenate(out_chunks, axis=0)
        return features


def verify_cosine_parity():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, _, _, exp_c, _ = load_locks()
    th = exp_c["P3_fastcond"]["track_high_thresh"]
    pred_opts = {k: cfg[k] for k in ("conf", "iou", "classes", "max_det")}
    det = YOLO(str(ENGINES["544x960"][0]), task="detect")
    cpu_enc = FastEncoder("cuda:0", precision="fp16", use_cuda_graph=True)
    gpu_enc = GpuCropFastEncoder("cuda:0", precision="fp16", use_cuda_graph=True)

    folder = ROOT / "data/raw/MOT17/train/MOT17-04-FRCNN"
    info = configparser.ConfigParser()
    info.read(folder / "seqinfo.ini")
    first = info["Sequence"].getint("seqLength") // 2 + 1

    cosines = []
    for i in range(50):
        img = cv2.imread(str(folder / "img1" / f"{first + i:06d}.jpg"))
        boxes = det.predict(img, imgsz=(544, 960), device=0, verbose=False, **pred_opts)[0].boxes.cpu().numpy()
        f_cpu = cpu_enc(img, boxes, th)
        f_gpu = gpu_enc(img, boxes, th)
        valid = np.any(f_cpu != 0, axis=1) & np.any(f_gpu != 0, axis=1)
        if np.any(valid):
            c = np.sum(f_cpu[valid] * f_gpu[valid], axis=1)
            cosines.extend(c.tolist())

    res = {
        "n_boxes": len(cosines),
        "mean_cosine": round(float(np.mean(cosines)), 6),
        "p05_cosine": round(float(np.percentile(cosines, 5)), 6),
        "min_cosine": round(float(np.min(cosines)), 6),
    }
    (OUT / "parity.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[parity]", json.dumps(res), flush=True)
    return res


def bench_worker(mode, res_tag, repeat):
    cfg, assoc_lock, fast_lock, exp_c, exp_d = load_locks()
    p3 = exp_c["P3_fastcond"]
    th, w = p3["track_high_thresh"], p3["weight"]
    pred_opts = {k: cfg[k] for k in ("conf", "iou", "classes", "max_det")}
    eng_path, imgsz = ENGINES[res_tag]
    detector = YOLO(str(eng_path), task="detect")
    is_gpu_crop = mode in ("gpu_crop", "gpu_crop_async")
    is_async = mode == "gpu_crop_async"
    encoder = GpuCropFastEncoder("cuda:0", precision="fp16", use_cuda_graph=True) if is_gpu_crop else FastEncoder("cuda:0", precision="fp16", use_cuda_graph=True)
    cv2.setNumThreads(2)
    sync = torch.cuda.synchronize
    warmup, frames = 20, 80

    rows = []
    arm = f"{res_tag}_{mode}"
    with ThreadPoolExecutor(max_workers=2) as pool:
        for name in ("MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-05-FRCNN"):
            folder = ROOT / "data/raw/MOT17/train" / name
            info = configparser.ConfigParser()
            info.read(folder / "seqinfo.ini")
            first = info["Sequence"].getint("seqLength") // 2 + 1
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

            gmc_obj = GMC(method="sparseOptFlow", downscale=exp_d["downscale"])
            t_cfg = json.loads(json.dumps(cfg))
            t_cfg["tracker"]["track_high_thresh"] = th
            t_cfg["tracker"]["new_track_thresh"] = th
            t_cfg["weight"] = w
            tracker = EnhancedCMCConditionalTracker(
                t_cfg, clear_iou=fast_lock["clear_iou"], refresh_stride=fast_lock["refresh_stride"],
                conditional=True, extract_fn=extract_fn, gmc=None if is_async else _TGMC(gmc_obj),
                nsa_kalman=True, density_switch=35, base_th=th, base_w=w, dense_th=0.25, dense_w=0.25,
            )
            tracker.policy_name = assoc_lock["policy"]

            # Prefetch first frame if async
            next_fut = pool.submit(cv2.imread, str(folder / "img1" / f"{first:06d}.jpg")) if is_async else None
            for i in range(warmup + frames):
                if i == warmup:
                    sync()
                    torch.cuda.reset_peak_memory_stats()
                frame = first + i
                t0 = perf_counter()
                if is_async:
                    image = next_fut.result()
                    if i + 1 < warmup + frames:
                        next_fut = pool.submit(cv2.imread, str(folder / "img1" / f"{frame + 1:06d}.jpg"))
                    t1 = perf_counter()
                    # Overlap CPU sparseOptFlow CMC with GPU YOLO inference
                    cmc_fut = pool.submit(gmc_obj.apply, image, np.empty((0, 4), dtype=np.float32))
                    pred = detector.predict(image, imgsz=imgsz, device=0, verbose=False, **pred_opts)[0]
                    boxes = pred.boxes.cpu().numpy()
                    sync()
                    t2 = perf_counter()
                    tc0 = perf_counter()
                    warp = cmc_fut.result()
                    state["cmc_ms"] = 1000.0 * (perf_counter() - tc0)
                    tracker.current_warp = warp
                else:
                    image = cv2.imread(str(folder / "img1" / f"{frame:06d}.jpg"))
                    t1 = perf_counter()
                    pred = detector.predict(image, imgsz=imgsz, device=0, verbose=False, **pred_opts)[0]
                    boxes = pred.boxes.cpu().numpy()
                    sync()
                    t2 = perf_counter()
                    state["cmc_ms"] = 0.0
                    tracker.current_warp = None

                state["image"] = image
                state["boxes"] = boxes
                state["osnet_ms"] = 0.0
                tracks = tracker.update(boxes, image)
                t3 = perf_counter()
                if i >= warmup:
                    rows.append(dict(
                        method=arm, repeat=repeat, sequence=name, frame=frame,
                        decode_ms=1000.0 * (t1 - t0), yolo_ms=1000.0 * (t2 - t1),
                        cmc_ms=state["cmc_ms"], osnet_ms=state["osnet_ms"],
                        tracking_ms=1000.0 * (t3 - t2) - state["osnet_ms"] - (0.0 if is_async else state["cmc_ms"]),
                        total_ms=1000.0 * (t3 - t0), detections=len(boxes), tracks=len(tracks),
                        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                    ))
            print(f"[bench] {arm} r{repeat} {name}", flush=True)

    perf_dir = OUT / "performance"
    perf_dir.mkdir(parents=True, exist_ok=True)
    with (perf_dir / f"{arm}_{repeat}.csv").open("w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=rows[0])
        wtr.writeheader()
        wtr.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-worker", default=None)
    parser.add_argument("--res", default="544x960")
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if args.bench_worker:
        bench_worker(args.bench_worker, args.res, args.repeat)
        return

    verify_cosine_parity()
    perf_dir = OUT / "performance"
    perf_dir.mkdir(parents=True, exist_ok=True)
    combos = [(r, m) for r in ("544x960", "736x1280") for m in ("sync_cpu_crop", "gpu_crop", "gpu_crop_async")]
    for repeat in (1, 2, 3):
        order = list(reversed(combos)) if repeat == 2 else list(combos)
        for res_tag, mode in order:
            arm = f"{res_tag}_{mode}"
            dest = perf_dir / f"{arm}_{repeat}.csv"
            if dest.exists() and sum(1 for _ in dest.open()) == 241:
                continue
            subprocess.run([sys.executable, "-u", __file__, "--bench-worker", mode, "--res", res_tag, "--repeat", str(repeat)], check=True)

    summary = []
    for res_tag, mode in combos:
        arm = f"{res_tag}_{mode}"
        repeats = [list(csv.DictReader((perf_dir / f"{arm}_{r}.csv").open(newline=""))) for r in (1, 2, 3)]
        rows = sum(repeats, [])
        lat = [float(r["total_ms"]) for r in rows]
        rfps = [1000.0 / np.mean([float(r["total_ms"]) for r in run]) for run in repeats]
        summary.append(dict(
            method=arm, frames=len(rows), fps=round(1000.0 / np.mean(lat), 3),
            fps_min=round(min(rfps), 3), fps_max=round(max(rfps), 3),
            mean_ms=round(np.mean(lat), 3), p50_ms=round(np.median(lat), 3),
            p95_ms=round(np.percentile(lat, 95), 3),
            decode_ms=round(np.mean([float(r["decode_ms"]) for r in rows]), 3),
            yolo_ms=round(np.mean([float(r["yolo_ms"]) for r in rows]), 3),
            cmc_wait_ms=round(np.mean([float(r["cmc_ms"]) for r in rows]), 3),
            osnet_ms=round(np.mean([float(r["osnet_ms"]) for r in rows]), 3),
            tracking_ms=round(np.mean([float(r["tracking_ms"]) for r in rows]), 3),
            peak_allocated_mib=round(max(float(r["peak_allocated_mib"]) for r in rows), 2),
            peak_reserved_mib=round(max(float(r["peak_reserved_mib"]) for r in rows), 2),
        ))
    write(perf_dir / "summary.csv", summary)
    (OUT / "summary.json").write_text(json.dumps({
        "parity": json.loads((OUT / "parity.json").read_text()),
        "performance": summary,
    }, indent=2), encoding="utf-8")
    print(f"Saved {OUT / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
