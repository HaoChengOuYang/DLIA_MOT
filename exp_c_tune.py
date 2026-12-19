"""Experiment C: retune tracker thresholds on MOT17 tune for ch_mot17_yolo11s_960 and evaluate MOT17/MOT20."""
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from detector_modes import CHUNK, configs, load_chunk, sequences
from detector_strengthening import DATA as MOT17_DATA, windows
from eval_b0 import evaluate
from fast_reid import ConditionalCombinedTracker, FastEncoder
from optimize import write
from run_b0 import BYTETracker, IterableSimpleNamespace
from run_b1 import ROOT, Boxes, digest

WEIGHTS = ROOT / "runs/detect/ch_mot17_yolo11s_960/weights/best.pt"
RUNS = ROOT / "runs/exp_c"
OUT = ROOT / "results/exp_c"
HIGH_THRESHS = (0.25, 0.35, 0.45, 0.55)
WEIGHTS_GRID = (0.05, 0.15, 0.25)


def build_tune_cache(cfg):
    out = RUNS / "tune_cache"
    out.mkdir(parents=True, exist_ok=True)
    seqs = list(windows("tune"))
    w_sha = digest(WEIGHTS)
    stamp = out / "ready.json"
    expected = {"split": "tune", "imgsz": 960, "weights_sha256": w_sha, "sequences": seqs}
    if stamp.exists() and json.loads(stamp.read_text()) == expected:
        return seqs

    detector = YOLO(str(WEIGHTS))
    encoder = FastEncoder("cuda:0", precision="fp16", use_cuda_graph=True)
    pred_opts = {k: cfg[k] for k in ("conf", "iou", "classes", "max_det")}
    cv2.setNumThreads(2)
    min_thresh = min(HIGH_THRESHS)

    for name, n, first in seqs:
        path = out / f"{name}_960.npz"
        if path.exists():
            load_chunk(path, n)
            continue
        boxes, features = [], []
        for i in range(n):
            source = MOT17_DATA / name / "img1" / f"{first + i:06d}.jpg"
            image = cv2.imread(str(source))
            if image is None:
                raise FileNotFoundError(source)
            det = detector.predict(image, imgsz=960, device=0, verbose=False, **pred_opts)[0].boxes.cpu().numpy().data.copy()
            boxes.append(det)
            features.append(encoder(image, Boxes(det, image.shape[:2]), min_thresh))
        temp = path.with_suffix(".tmp.npz")
        np.savez(temp, boxes=np.concatenate(boxes), vectors=np.concatenate(features),
                 offsets=np.cumsum([0] + [len(b) for b in boxes]))
        load_chunk(temp, n)
        temp.replace(path)
        print("exp_c tune cache", name, n, flush=True)
    stamp.write_text(json.dumps(expected, indent=2))
    return seqs


def run_tune(cfg):
    seqs = build_tune_cache(cfg)
    lock = json.loads((ROOT / "results/association/locked.json").read_text())
    fast_lock = json.loads((ROOT / "results/fast_reid/locked.json").read_text())
    lengths = {name: n for name, n, _ in seqs}

    tune_data = {}
    for name, n, _ in seqs:
        b960, f960, o960 = load_chunk(RUNS / "tune_cache" / f"{name}_960.npz", n)
        tune_data[name] = [
            (Boxes(b960[o960[i]:o960[i + 1]], (1, 1)), f960[o960[i]:o960[i + 1]])
            for i in range(n)
        ]

    configs_to_try = [("B0", th, 0.0) for th in HIGH_THRESHS] + [
        ("P3_fastcond", th, w) for th in HIGH_THRESHS for w in WEIGHTS_GRID
    ]
    rows = []
    for method, th, w in configs_to_try:
        tag = f"{method}_th{int(round(th * 100))}_w{int(round(w * 100))}"
        work = RUNS / "tune_eval" / tag
        arm_cache = work / "arm_row.json"
        if arm_cache.exists():
            rows.append(json.loads(arm_cache.read_text()))
            continue

        tracker_name = "B0" if method == "B0" else "P3"
        for name in lengths:
            gt = Path(f"gt/{name}/gt/gt.txt")
            (work / gt).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / "runs/b0/tune/all" / gt, work / gt)

        t_cfg = json.loads(json.dumps(cfg))
        t_cfg["tracker"]["track_high_thresh"] = th
        t_cfg["tracker"]["new_track_thresh"] = th
        t_cfg["weight"] = w

        for name, n in lengths.items():
            if method == "B0":
                tracker = BYTETracker(IterableSimpleNamespace(**t_cfg["tracker"]))
            else:
                tracker = ConditionalCombinedTracker(
                    t_cfg, clear_iou=fast_lock["clear_iou"],
                    refresh_stride=fast_lock["refresh_stride"], conditional=True,
                )
                tracker.policy_name = lock["policy"]

            dest = work / "trackers" / tracker_name / "data" / f"{name}.txt"
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("w") as stream:
                for frame, (boxes, feat) in enumerate(tune_data[name], 1):
                    if method != "B0":
                        tracker.features = feat
                    for x, y, r, b, tid, score, *_ in tracker.update(boxes, None):
                        stream.write(
                            f"{frame},{int(tid)},{x:.4f},{y:.4f},{r - x:.4f},{b - y:.4f},{score:.6f},-1,-1,-1\n"
                        )
        comb = evaluate(work, lengths, tracker_name)[-1]
        row = dict(method=method, track_high_thresh=th, new_track_thresh=th, weight=w, **comb)
        arm_cache.write_text(json.dumps(row, indent=2))
        rows.append(row)
        print("exp_c tune", tag, "HOTA=", row["HOTA"], "MOTA=", row["MOTA"], "IDSW=", row["IDSW"], flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "tune.csv", rows)

    best_b0 = max([r for r in rows if r["method"] == "B0"], key=lambda r: (r["HOTA"], r["MOTA"], -r["IDSW"]))
    best_p3 = max([r for r in rows if r["method"] == "P3_fastcond"], key=lambda r: (r["HOTA"], r["MOTA"], -r["IDSW"]))
    locked = {
        "weights_sha256": digest(WEIGHTS),
        "B0": best_b0,
        "P3_fastcond": best_p3,
    }
    (OUT / "locked.json").write_text(json.dumps(locked, indent=2))
    print("EXP C LOCKED B0:", best_b0["track_high_thresh"], "HOTA=", best_b0["HOTA"])
    print("EXP C LOCKED P3:", best_p3["track_high_thresh"], "weight=", best_p3["weight"], "HOTA=", best_p3["HOTA"])
    return locked


def eval_locked(dataset, cfg, locked):
    lock = json.loads((ROOT / "results/association/locked.json").read_text())
    fast_lock = json.loads((ROOT / "results/fast_reid/locked.json").read_text())
    seqs = sequences(dataset)
    lengths = {name: n for name, n, _, _ in seqs}
    gt_base = ROOT / ("runs/b0/test/all" if dataset == "MOT17" else "runs/mot20")
    cache_dir = ROOT / "runs/exp_b/cache" / dataset / "960"

    rows = []
    for method in ("B0", "P3_fastcond"):
        work = RUNS / "eval" / dataset / method
        arm_cache = work / "arm_rows.json"
        if arm_cache.exists():
            print("exp_c skip arm", dataset, method, flush=True)
            rows.extend(json.loads(arm_cache.read_text()))
            continue

        choice = locked[method]
        t_cfg = json.loads(json.dumps(cfg))
        t_cfg["tracker"]["track_high_thresh"] = choice["track_high_thresh"]
        t_cfg["tracker"]["new_track_thresh"] = choice["new_track_thresh"]
        t_cfg["weight"] = choice["weight"]
        tracker_name = "B0" if method == "B0" else "P3"

        for name in lengths:
            gt = Path(f"gt/{name}/gt/gt.txt")
            (work / gt).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(gt_base / gt, work / gt)

        agg = {"eligible": 0, "extracted": 0, "skipped": 0, "frames": 0}
        for name, n, _, _ in seqs:
            if method == "B0":
                tracker = BYTETracker(IterableSimpleNamespace(**t_cfg["tracker"]))
            else:
                tracker = ConditionalCombinedTracker(
                    t_cfg, clear_iou=fast_lock["clear_iou"],
                    refresh_stride=fast_lock["refresh_stride"], conditional=True,
                )
                tracker.policy_name = lock["policy"]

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
                        if method != "B0":
                            tracker.features = feat
                        for x, y, r, b, tid, score, *_ in tracker.update(Boxes(det, (1, 1)), None):
                            stream.write(
                                f"{frame},{int(tid)},{x:.4f},{y:.4f},{r - x:.4f},{b - y:.4f},{score:.6f},-1,-1,-1\n"
                            )
            if method != "B0":
                for k in agg:
                    agg[k] += tracker.reid_stats[k]

        skip_pct = round(100.0 * agg["skipped"] / max(1, agg["eligible"]), 2) if method != "B0" else ""
        arm_rows = [
            dict(
                dataset=dataset, mode="global960", method=method,
                track_high_thresh=choice["track_high_thresh"], weight=choice["weight"],
                **r, skip_pct=skip_pct if r["sequence"] == "COMBINED_SEQ" else "",
            )
            for r in evaluate(work, lengths, tracker_name, benchmark=dataset)
        ]
        arm_cache.write_text(json.dumps(arm_rows, indent=2))
        rows.extend(arm_rows)

    out_csv = OUT / f"{dataset.lower()}_metrics.csv"
    write(out_csv, rows)
    print("Saved", out_csv, flush=True)


def main():
    cfg, _ = configs()
    locked = run_tune(cfg)
    eval_locked("MOT17", cfg, locked)
    eval_locked("MOT20", cfg, locked)


if __name__ == "__main__":
    main()
