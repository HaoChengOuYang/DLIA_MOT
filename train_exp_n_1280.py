"""Exp N (#6b): Short fine-tuning of YOLO11m at native 1280px (0-40% MOT17 + CrowdHuman, zero-leakage)."""
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.trackers.utils.gmc import GMC

from detector_modes import sequences
from detector_strengthening import DATA as MOT17_DATA, windows
from eval_b0 import evaluate
from exp_h_acc import EnhancedCMCConditionalTracker, load_locks
from exp_k_fast_pipe import GpuCropFastEncoder
from exp_p1_final import FinalProp1Tracker
from exp_p1_v2 import seq_fps
from optimize import write
from run_b1 import ROOT, Boxes, digest

INIT_WEIGHTS = ROOT / "runs/detect/ch_mot17_yolo11m_960/weights/best.pt"
DATA_YAML = ROOT / "data/crowdhuman_yolo/mot17_ch_mix_stage2.yaml"
RUN_DIR = ROOT / "runs/detect/ch_mot17_yolo11m_1280"
BEST_PT = RUN_DIR / "weights/best.pt"
LAST_PT = RUN_DIR / "weights/last.pt"
EVAL_RUNS = ROOT / "runs/exp_n_1280_ft"
OUT = ROOT / "results/exp_n_1280_ft"


def train_1280():
    if BEST_PT.is_file() and (RUN_DIR / "results.csv").is_file():
        lines = (RUN_DIR / "results.csv").read_text().strip().splitlines()
        if len(lines) >= 13:
            print(f"[train] skip (already completed {len(lines)-1} epochs)", flush=True)
            return
    if LAST_PT.is_file() and (RUN_DIR / "results.csv").is_file():
        lines = (RUN_DIR / "results.csv").read_text().strip().splitlines()
        if 1 < len(lines) < 13:
            print(f"[train] resuming YOLO11m@1280 from {LAST_PT} (completed {len(lines)-1}/12 epochs)...", flush=True)
            YOLO(str(LAST_PT)).train(resume=True)
            print("[train] resumed training finished", flush=True)
            return
    for batch in (2, 1):
        try:
            print(f"[train] starting YOLO11m@1280 fine-tune batch={batch} nbs=32 epochs=12...", flush=True)
            model = YOLO(str(INIT_WEIGHTS))
            model.train(
                data=str(DATA_YAML),
                imgsz=1280,
                epochs=12,
                batch=batch,
                nbs=32,
                lr0=0.0005,
                lrf=0.05,
                cos_lr=True,
                amp=True,
                workers=2,
                device=0,
                project=str(ROOT / "runs/detect"),
                name="ch_mot17_yolo11m_1280",
                exist_ok=True,
                patience=12,
                close_mosaic=4,
            )
            print(f"[train] finished YOLO11m@1280 (batch={batch})", flush=True)
            return
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"[train] OOM at batch={batch}, retrying smaller batch...", flush=True)
            if batch == 1:
                raise


def cache_and_eval(split, seq_specs, img_dir_fn, weights_path, tag, tracker_kind="d35_nsa"):
    cfg, assoc_lock, fast_lock, exp_c, exp_d = load_locks()
    p3 = exp_c["P3_fastcond"]
    th, w = p3["track_high_thresh"], p3["weight"]
    pred_opts = {k: cfg[k] for k in ("conf", "iou", "classes", "max_det")}
    downscale = exp_d["downscale"]

    work = EVAL_RUNS / "eval" / split / tag
    arm_cache = work / "arm_rows.json"
    if arm_cache.exists():
        return json.loads(arm_cache.read_text())

    # Share detection/feature/warp cache across tracker variants on the same split
    cache_dir = EVAL_RUNS / "cache" / split / "m1280_ft"
    warp_dir = EVAL_RUNS / "warps" / split / "m1280_ft"
    cache_dir.mkdir(parents=True, exist_ok=True)
    warp_dir.mkdir(parents=True, exist_ok=True)

    detector = None
    encoder = None
    cv2.setNumThreads(2)
    for name, n, first in seq_specs:
        npz_path = cache_dir / f"{name}.npz"
        warp_path = warp_dir / f"{name}.npy"
        if npz_path.exists() and warp_path.exists():
            continue
        if detector is None:
            detector = YOLO(str(weights_path))
            encoder = GpuCropFastEncoder("cuda:0", precision="fp16", use_cuda_graph=True)
        gmc = GMC(method="sparseOptFlow", downscale=downscale)
        img_dir = img_dir_fn(name)
        boxes_list, feats_list = [], []
        warps = np.zeros((n, 2, 3), dtype=np.float32)
        for i in range(n):
            img = cv2.imread(str(img_dir / f"{first + i:06d}.jpg"))
            det = detector.predict(img, imgsz=1280, device=0, verbose=False, **pred_opts)[0].boxes.cpu().numpy().data.copy()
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
        print(f"[ft cache] {split}/m1280_ft {name} ({n})", flush=True)
    if detector is not None:
        del detector, encoder
        torch.cuda.empty_cache()

    lengths = {name: n for name, n, _ in seq_specs}
    gt_base = ROOT / ("runs/b0/tune/all" if split == "tune" else "runs/b0/test/all")
    for name in lengths:
        gt = Path(f"gt/{name}/gt/gt.txt")
        (work / gt).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(gt_base / gt, work / gt)

    t_cfg = json.loads(json.dumps(cfg))
    t_cfg["tracker"]["track_high_thresh"] = th
    t_cfg["tracker"]["new_track_thresh"] = th
    t_cfg["weight"] = w
    t_cfg["policy"] = assoc_lock["policy"]
    for name, n, _ in seq_specs:
        if tracker_kind == "imm_v2":
            tracker = FinalProp1Tracker(t_cfg, variant="P1_C_imm_v2", fps=seq_fps(name))
        else:
            tracker = EnhancedCMCConditionalTracker(
                t_cfg, clear_iou=fast_lock["clear_iou"], refresh_stride=fast_lock["refresh_stride"],
                conditional=True, gmc=None, nsa_kalman=True, density_switch=35,
                base_th=th, base_w=w, dense_th=0.25, dense_w=0.25,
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

    rows = [dict(split=split, variant=tag, **r) for r in evaluate(work, lengths, "P3", benchmark="MOT17")]
    arm_cache.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    comb = [r for r in rows if r["sequence"] == "COMBINED_SEQ"][0]
    print(f"[{split}] {tag} | HOTA={comb['HOTA']:.4f} IDF1={comb['IDF1']:.4f} MOTA={comb['MOTA']:.4f} IDSW={comb['IDSW']}", flush=True)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train_1280()
    sha = digest(BEST_PT)

    tune_specs = list(windows("tune"))
    test_specs = [(nm, n, first) for nm, n, first, _ in sequences("MOT17")]
    seq_img_dirs = {nm: d for nm, _, _, d in sequences("MOT17")}

    t_rows = []
    for tag, kind in (("m1280_ft_d35_nsa", "d35_nsa"), ("m1280_ft_imm_v2", "imm_v2")):
        res = cache_and_eval("tune", tune_specs, lambda nm: MOT17_DATA / nm / "img1", BEST_PT, tag, tracker_kind=kind)
        t_rows.append([r for r in res if r["sequence"] == "COMBINED_SEQ"][0])
    write(OUT / "tune.csv", t_rows)

    mot17_rows = []
    for tag, kind in (("m1280_ft_d35_nsa", "d35_nsa"), ("m1280_ft_imm_v2", "imm_v2")):
        mot17_rows.extend(cache_and_eval("test", test_specs, lambda nm: seq_img_dirs[nm], BEST_PT, tag, tracker_kind=kind))
    write(OUT / "mot17_metrics.csv", mot17_rows)

    (OUT / "summary.json").write_text(json.dumps({
        "weights_path": str(BEST_PT.relative_to(ROOT)),
        "weights_sha256": sha,
        "tune_combined": t_rows,
        "mot17_combined": [r for r in mot17_rows if r["sequence"] == "COMBINED_SEQ"],
    }, indent=2), encoding="utf-8")
    print(f"Saved {OUT / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
