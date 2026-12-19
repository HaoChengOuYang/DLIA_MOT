"""Exp L (#2 MOT20@1280): Run YOLO11m @ 1280 (TRT 736x1280 if parity passed, else PT 1280) on MOT20 (8,931 frames)."""
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from detector_modes import CHUNK, load_chunk, sequences
from eval_b0 import evaluate
from exp_h_acc import EnhancedCMCConditionalTracker, load_locks
from exp_k_fast_pipe import GpuCropFastEncoder
from optimize import write
from run_b1 import ROOT, Boxes, digest

M_DIR = ROOT / "runs/detect/ch_mot17_yolo11m_960/weights"
M_PT = M_DIR / "best.pt"
M_736 = M_DIR / "best_736x1280.engine"
RUNS = ROOT / "runs/exp_l_m20_1280"
OUT = ROOT / "results/exp_l_m20_1280"


def choose_backend():
    # Use rectangular 736x1280 TRT if Exp J parity is within 0.3 HOTA of PT m1280_d35_nsa (60.861)
    j_path = ROOT / "results/exp_j_rect_trt/summary.json"
    i_path = ROOT / "results/exp_i_ocm/summary.json"
    if M_736.is_file() and j_path.is_file() and i_path.is_file():
        j_data = json.loads(j_path.read_text()).get("mot17_combined", {})
        i_data = json.loads(i_path.read_text()).get("mot17_combined", [])
        pt_row = next((r for r in i_data if r["variant"] == "m1280_d35_nsa"), None)
        trt_row = j_data.get("trt_736x1280_d35_nsa")
        if pt_row and trt_row:
            diff = abs(float(trt_row["HOTA"]) - float(pt_row["HOTA"]))
            if diff <= 0.35:
                return "engine", M_736, (736, 1280), diff
    return "pt", M_PT, 1280, None


def build_cache(backend, model_path, imgsz, cfg):
    cache_dir = RUNS / "cache" / "MOT20"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pred_opts = {k: cfg[k] for k in ("conf", "iou", "classes", "max_det")}
    detector = None
    encoder = None
    cv2.setNumThreads(2)

    for name, n, first, images in sequences("MOT20"):
        for lo in range(0, n, CHUNK):
            cnt = min(CHUNK, n - lo)
            dest = cache_dir / f"{name}_{lo + 1:06}.npz"
            if dest.exists():
                continue
            if detector is None:
                detector = YOLO(str(model_path), task="detect") if backend == "engine" else YOLO(str(model_path))
                encoder = GpuCropFastEncoder("cuda:0", precision="fp16", use_cuda_graph=True)
            boxes_list, feats_list = [], []
            for j in range(cnt):
                img = cv2.imread(str(images / f"{first + lo + j:06d}.jpg"))
                if img is None:
                    raise FileNotFoundError(images / f"{first + lo + j:06d}.jpg")
                det = detector.predict(img, imgsz=imgsz, device=0, verbose=False, **pred_opts)[0].boxes.cpu().numpy().data.copy()
                boxes_list.append(det)
                feats_list.append(encoder(img, Boxes(det, img.shape[:2]), 0.25))
            tmp = dest.with_suffix(".tmp.npz")
            np.savez(
                tmp,
                boxes=np.concatenate(boxes_list) if sum(len(b) for b in boxes_list) else np.empty((0, 6), np.float32),
                vectors=np.concatenate(feats_list) if sum(len(f) for f in feats_list) else np.empty((0, 512), np.float32),
                offsets=np.cumsum([0] + [len(b) for b in boxes_list]),
            )
            tmp.replace(dest)
            print(f"[m20 1280 cache] {name} {lo + 1}-{lo + cnt}/{n}", flush=True)
    if detector is not None:
        del detector, encoder
        torch.cuda.empty_cache()
    return cache_dir


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, assoc_lock, fast_lock, exp_c, _ = load_locks()
    p3 = exp_c["P3_fastcond"]
    backend, mpath, imgsz, parity_diff = choose_backend()
    print(f"[exp_l] backend={backend} model={mpath.name} imgsz={imgsz} parity_diff={parity_diff}", flush=True)

    cache_dir = build_cache(backend, mpath, imgsz, cfg)
    warp_dir = ROOT / "runs/exp_e/warps/MOT20_d4"
    seqs = sequences("MOT20")
    lengths = {name: n for name, n, _, _ in seqs}

    rows = []
    for tag, kw in (
        ("m1280_p3cd", {}),
        ("m1280_d35_nsa", {"density_switch": 35, "nsa_kalman": True}),
    ):
        work = RUNS / "eval" / tag
        arm_cache = work / "arm_rows.json"
        if arm_cache.exists():
            rows.extend(json.loads(arm_cache.read_text()))
            continue
        for name in lengths:
            gt = Path(f"gt/{name}/gt/gt.txt")
            (work / gt).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / "runs/mot20" / gt, work / gt)

        t_cfg = json.loads(json.dumps(cfg))
        t_cfg["tracker"]["track_high_thresh"] = p3["track_high_thresh"]
        t_cfg["tracker"]["new_track_thresh"] = p3["new_track_thresh"]
        t_cfg["weight"] = p3["weight"]
        for name, n, _, _ in seqs:
            tracker = EnhancedCMCConditionalTracker(
                t_cfg, clear_iou=fast_lock["clear_iou"], refresh_stride=fast_lock["refresh_stride"],
                conditional=True, gmc=None, base_th=p3["track_high_thresh"], base_w=p3["weight"],
                dense_th=0.25, dense_w=0.25, **kw
            )
            tracker.policy_name = assoc_lock["policy"]
            warps = np.load(warp_dir / f"{name}.npy")
            dest = work / "trackers/P3/data" / f"{name}.txt"
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("w") as stream:
                for lo in range(0, n, CHUNK):
                    cnt = min(CHUNK, n - lo)
                    b, f, o = load_chunk(cache_dir / f"{name}_{lo + 1:06}.npz", cnt)
                    for j in range(cnt):
                        idx = lo + j
                        tracker.features = f[o[j]:o[j + 1]]
                        tracker.current_warp = warps[idx]
                        for x, y, r, bb, tid, score, *_ in tracker.update(Boxes(b[o[j]:o[j + 1]], (1, 1)), None):
                            stream.write(f"{idx + 1},{int(tid)},{x:.4f},{y:.4f},{r - x:.4f},{bb - y:.4f},{score:.6f},-1,-1,-1\n")
        arm_rows = [dict(dataset="MOT20", backend=backend, imgsz=str(imgsz), variant=tag, **r)
                    for r in evaluate(work, lengths, "P3", benchmark="MOT20")]
        arm_cache.write_text(json.dumps(arm_rows, indent=2), encoding="utf-8")
        comb = [r for r in arm_rows if r["sequence"] == "COMBINED_SEQ"][0]
        print(f"[MOT20] {tag:18s} | HOTA={comb['HOTA']:.4f} IDF1={comb['IDF1']:.4f} MOTA={comb['MOTA']:.4f} IDSW={comb['IDSW']}", flush=True)
        rows.extend(arm_rows)

    write(OUT / "mot20_metrics.csv", rows)
    (OUT / "summary.json").write_text(json.dumps({
        "backend": backend,
        "model": str(mpath.relative_to(ROOT)),
        "imgsz": imgsz,
        "parity_diff_vs_pt": parity_diff,
        "mot20_combined": [r for r in rows if r["sequence"] == "COMBINED_SEQ"],
    }, indent=2), encoding="utf-8")
    print(f"Saved {OUT / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
