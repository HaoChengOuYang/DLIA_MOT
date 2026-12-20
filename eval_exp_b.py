"""Evaluate Experiment B (ch_mot17_yolo11s_960) on MOT17 test and MOT20 with B0 and Fast P3."""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from detector_modes import CHUNK, configs, fuse_inputs, load_chunk, sequences
from eval_b0 import evaluate
from fast_reid import ConditionalCombinedTracker, FastEncoder
from optimize import write
from run_b1 import ROOT, Boxes, digest
from track20 import tracker_for

WEIGHTS = ROOT / "runs/detect/ch_mot17_yolo11s_960/weights/best.pt"
RUNS = ROOT / "runs/exp_b"
OUT = ROOT / "results/exp_b"


def build_cache(dataset, size, cfg, weights_path):
    out = RUNS / "cache" / dataset / str(size)
    out.mkdir(parents=True, exist_ok=True)
    w_sha = digest(weights_path)
    provenance = {"dataset": dataset, "input_size": size, "weights_sha256": w_sha,
                  "conf": cfg["conf"], "iou": cfg["iou"], "classes": cfg["classes"],
                  "max_det": cfg["max_det"], "osnet_sha256": cfg["osnet_sha256"]}
    stamp = out / "config.json"
    if stamp.exists() and json.loads(stamp.read_text()) != provenance:
        raise ValueError(f"Existing exp_b cache has mismatched config: {out}")
    stamp.write_text(json.dumps(provenance, indent=2))

    detector = None
    encoder = None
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
                    source = images / f"{first + i:06d}.jpg"
                    image = cv2.imread(str(source))
                    if image is None:
                        raise FileNotFoundError(source)
                    det = detector.predict(image, imgsz=size, device=0, verbose=False, **pred_opts)[0].boxes.cpu().numpy().data.copy()
                    boxes.append(det)
                    features.append(encoder(image, Boxes(det, image.shape[:2]), thresh))
                temp = path.with_suffix(".tmp.npz")
                np.savez(temp, boxes=np.concatenate(boxes), vectors=np.concatenate(features),
                         offsets=np.cumsum([0] + [len(row) for row in boxes]))
                load_chunk(temp, length)
                temp.replace(path)
            hashes[path.name] = digest(path)
            print("cache", dataset, size, name, lo + length, n, flush=True)
    (out / "sha256.json").write_text(json.dumps(hashes, indent=2))
    return hashes


def eval_dataset(dataset, cfg, weights_path):
    build_cache(dataset, 640, cfg, weights_path)
    build_cache(dataset, 960, cfg, weights_path)

    lock = json.loads((ROOT / "results/association/locked.json").read_text())
    fast_lock = json.loads((ROOT / "results/fast_reid/locked.json").read_text())
    tracker_cfg = dict(cfg, weight=lock["weight"])

    seqs = sequences(dataset)
    lengths = {name: n for name, n, _, _ in seqs}
    gt_base = ROOT / ("runs/b0/test/all" if dataset == "MOT17" else "runs/mot20")

    arms = [
        ("global640", "B0"),
        ("global640", "P3_fastcond"),
        ("global960", "B0"),
        ("global960", "P3_fp16graph"),
        ("global960", "P3_fastcond"),
        ("multiscale", "B0"),
        ("multiscale", "P3_fastcond"),
    ]
    rows = []
    for mode, variant in arms:
        work = RUNS / "eval" / dataset / mode / variant
        arm_cache = work / "arm_rows.json"
        if arm_cache.exists():
            print("skip arm", dataset, mode, variant, flush=True)
            rows.extend(json.loads(arm_cache.read_text()))
            continue

        tracker_name = "B0" if variant == "B0" else "P3"
        metrics_csv = work / "metrics.csv"
        if metrics_csv.exists() and (work / "evaluation" / tracker_name / "pedestrian_detailed.csv").exists():
            import csv as _csv
            with metrics_csv.open(newline="") as stream:
                existing = []
                for r in _csv.DictReader(stream):
                    existing.append({
                        "sequence": r["sequence"], "frames": int(r["frames"]),
                        "HOTA": float(r["HOTA"]), "IDF1": float(r["IDF1"]), "MOTA": float(r["MOTA"]),
                        "IDSW": int(r["IDSW"]), "CLR_TP": int(r["CLR_TP"]), "CLR_FP": int(r["CLR_FP"]),
                        "CLR_FN": int(r["CLR_FN"]), "Frag": int(r["Frag"]),
                    })
            arm_rows = [
                dict(dataset=dataset, mode=mode, method=variant, **r, skip_pct="")
                for r in existing
            ]
            arm_cache.write_text(json.dumps(arm_rows, indent=2))
            rows.extend(arm_rows)
            print("recovered arm from metrics.csv", dataset, mode, variant, flush=True)
            continue

        for name in lengths:
            gt = Path(f"gt/{name}/gt/gt.txt")
            (work / gt).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(gt_base / gt, work / gt)

        agg = {"eligible": 0, "extracted": 0, "skipped": 0, "frames_zero": 0, "frames": 0}
        for name, n, _, _ in seqs:
            if variant == "B0":
                tracker = tracker_for("B0")
            elif variant == "P3_fp16graph":
                tracker = ConditionalCombinedTracker(tracker_cfg, conditional=False)
                tracker.policy_name = lock["policy"]
            else:
                tracker = ConditionalCombinedTracker(
                    tracker_cfg, clear_iou=fast_lock["clear_iou"],
                    refresh_stride=fast_lock["refresh_stride"], conditional=True,
                )
                tracker.policy_name = lock["policy"]

            dest = work / "trackers" / tracker_name / "data" / f"{name}.txt"
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("w") as stream:
                for lo in range(0, n, CHUNK):
                    cnt = min(CHUNK, n - lo)
                    fn = f"{name}_{lo + 1:06}.npz"
                    b640, f640, o640 = load_chunk(RUNS / "cache" / dataset / "640" / fn, cnt)
                    b960, f960, o960 = load_chunk(RUNS / "cache" / dataset / "960" / fn, cnt)
                    for j in range(cnt):
                        frame = lo + j + 1
                        d640, vec640 = b640[o640[j]:o640[j + 1]], f640[o640[j]:o640[j + 1]]
                        d960, vec960 = b960[o960[j]:o960[j + 1]], f960[o960[j]:o960[j + 1]]
                        if mode == "global640":
                            det, feat = d640, vec640
                        elif mode == "global960":
                            det, feat = d960, vec960
                        else:
                            det, feat = fuse_inputs(d640, vec640, d960, vec960, cfg["max_det"])
                        if variant != "B0":
                            tracker.features = feat
                        for x, y, r, b, tid, score, *_ in tracker.update(Boxes(det, (1, 1)), None):
                            stream.write(
                                f"{frame},{int(tid)},{x:.4f},{y:.4f},{r - x:.4f},{b - y:.4f},{score:.6f},-1,-1,-1\n"
                            )
            if variant != "B0":
                for k in agg:
                    agg[k] += tracker.reid_stats[k]

        skip_pct = round(100.0 * agg["skipped"] / max(1, agg["eligible"]), 2) if variant == "P3_fastcond" else (0.0 if variant == "P3_fp16graph" else "")
        arm_rows = [
            dict(
                dataset=dataset, mode=mode, method=variant, **r,
                skip_pct=skip_pct if r["sequence"] == "COMBINED_SEQ" else "",
            )
            for r in evaluate(work, lengths, tracker_name, benchmark=dataset)
        ]
        arm_cache.write_text(json.dumps(arm_rows, indent=2))
        rows.extend(arm_rows)

    out_dir = OUT / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    write(out_dir / "sequence_metrics.csv", rows)
    print("Saved", out_dir / "sequence_metrics.csv", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("MOT17", "MOT20", "all"), default="all")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    args = parser.parse_args()

    if not args.weights.exists():
        raise FileNotFoundError(args.weights)
    cfg, _ = configs()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "config.json").write_text(json.dumps({
        "weights": str(args.weights),
        "weights_sha256": digest(args.weights),
        "osnet_sha256": cfg["osnet_sha256"],
        "association_locked": json.loads((ROOT / "results/association/locked.json").read_text()),
        "fast_reid_locked": json.loads((ROOT / "results/fast_reid/locked.json").read_text()),
        "detector_opts": {k: cfg[k] for k in ("conf", "iou", "classes", "max_det")},
    }, indent=2))

    for ds in (("MOT17", "MOT20") if args.dataset == "all" else (args.dataset,)):
        eval_dataset(ds, cfg, args.weights)


if __name__ == "__main__":
    main()
