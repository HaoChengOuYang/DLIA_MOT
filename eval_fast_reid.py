"""Tune conditional OSNet extraction on MOT17 tune and evaluate on MOT17 test and MOT20."""
import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch

from cache20 import CACHE as MOT20_CACHE640, LENGTHS as MOT20_LENGTHS
from detector_modes import CHUNK, MODES, configs, fuse_inputs, load_chunk, original17, sequences
from detector_strengthening import DATA as MOT17_DATA, Detector, windows
from eval_b0 import evaluate
from fast_reid import ConditionalCombinedTracker, FastEncoder
from optimize import write
from run_b1 import ROOT, Boxes, digest

RUNS = ROOT / "runs/fast_reid"
OUT = ROOT / "results/fast_reid"
CLEAR_IOUS = (0.60, 0.70, 0.80)
REFRESH_STRIDES = (3, 5, 10)


def build_mot17_tune_cache(cfg):
    out = RUNS / "tune"
    out.mkdir(parents=True, exist_ok=True)
    stamp = out / "ready.json"
    seqs = list(windows("tune"))
    if stamp.exists() and json.loads(stamp.read_text()) == {"split": "tune", "sequences": seqs}:
        return seqs

    detector = Detector(cfg)
    encoder = FastEncoder("cuda:0", precision="fp16", use_cuda_graph=True)
    cv2.setNumThreads(2)
    thresh = cfg["tracker"]["track_high_thresh"]
    for name, n, first in seqs:
        for size in (640, 960):
            path = out / f"{name}_{size}.npz"
            if path.exists():
                continue
            boxes, features = [], []
            for i in range(n):
                source = MOT17_DATA / name / "img1" / f"{first + i:06d}.jpg"
                image = cv2.imread(str(source))
                if image is None:
                    raise FileNotFoundError(source)
                det = detector.predict(image, size)[0]
                boxes.append(det)
                features.append(encoder(image, Boxes(det, image.shape[:2]), thresh))
            temp = path.with_suffix(".tmp.npz")
            np.savez(temp, boxes=np.concatenate(boxes), vectors=np.concatenate(features),
                     offsets=np.cumsum([0] + [len(b) for b in boxes]))
            load_chunk(temp, n)
            temp.replace(path)
            print("tune cache", name, size, n, flush=True)
    stamp.write_text(json.dumps({"split": "tune", "sequences": seqs}, indent=2))
    return seqs


def run_tune(cfg):
    seqs = build_mot17_tune_cache(cfg)
    lock = json.loads((ROOT / "results/association/locked.json").read_text())
    tracker_cfg = dict(cfg, weight=lock["weight"])
    cache_dir = RUNS / "tune"
    lengths = {name: n for name, n, _ in seqs}

    fused_data = {}
    for name, n, _ in seqs:
        b640, f640, o640 = load_chunk(cache_dir / f"{name}_640.npz", n)
        b960, f960, o960 = load_chunk(cache_dir / f"{name}_960.npz", n)
        rows = []
        for i in range(n):
            det, feat = fuse_inputs(
                b640[o640[i]:o640[i + 1]], f640[o640[i]:o640[i + 1]],
                b960[o960[i]:o960[i + 1]], f960[o960[i]:o960[i + 1]],
                cfg["max_det"],
            )
            rows.append((Boxes(det, (1, 1)), feat))
        fused_data[name] = rows

    candidates = [("fp16_graph", 0.0, 0, False)] + [
        ("fast_cond", ci, rs, True) for ci in CLEAR_IOUS for rs in REFRESH_STRIDES
    ]
    results = []
    for variant, clear_iou, refresh_stride, cond in candidates:
        tag = variant if not cond else f"{variant}_iou{int(round(clear_iou * 100))}_s{refresh_stride}"
        work = RUNS / "tune_eval" / tag
        for name in lengths:
            gt = Path(f"gt/{name}/gt/gt.txt")
            (work / gt).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / "runs/b0/tune/all" / gt, work / gt)
        agg = {"eligible": 0, "extracted": 0, "skipped": 0, "frames_zero": 0, "frames": 0}
        for name, n in lengths.items():
            tracker = ConditionalCombinedTracker(
                tracker_cfg, clear_iou=clear_iou, refresh_stride=refresh_stride, conditional=cond
            )
            tracker.policy_name = lock["policy"]
            dest = work / "trackers/P3/data" / f"{name}.txt"
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("w") as stream:
                for frame, (boxes, feat) in enumerate(fused_data[name], 1):
                    tracker.features = feat
                    for x, y, r, b, tid, score, *_ in tracker.update(boxes, None):
                        stream.write(f"{frame},{int(tid)},{x:.4f},{y:.4f},{r - x:.4f},{b - y:.4f},{score:.6f},-1,-1,-1\n")
            for k in agg:
                agg[k] += tracker.reid_stats[k]
        combined = evaluate(work, lengths, "P3")[-1]
        skip_pct = 100.0 * agg["skipped"] / max(1, agg["eligible"])
        row = dict(
            variant=variant, clear_iou=clear_iou, refresh_stride=refresh_stride,
            HOTA=combined["HOTA"], IDF1=combined["IDF1"], MOTA=combined["MOTA"], IDSW=combined["IDSW"],
            CLR_TP=combined["CLR_TP"], CLR_FP=combined["CLR_FP"], CLR_FN=combined["CLR_FN"], Frag=combined["Frag"],
            eligible_crops=agg["eligible"], extracted_crops=agg["extracted"], skipped_crops=agg["skipped"],
            skip_pct=round(skip_pct, 2), zero_reid_frames=agg["frames_zero"], total_frames=agg["frames"],
        )
        results.append(row)
        print("tune", tag, "HOTA=", row["HOTA"], "IDSW=", row["IDSW"], "skip%=", row["skip_pct"], flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "tune.csv", results)
    base_hota = results[0]["HOTA"]
    grid = [r for r in results if r["variant"] == "fast_cond"]
    eligible = [r for r in grid if r["HOTA"] >= base_hota - 0.15]
    winner = (max(eligible, key=lambda r: (r["skip_pct"], r["HOTA"], -r["IDSW"]))
              if eligible else max(grid, key=lambda r: (r["HOTA"], r["skip_pct"], -r["IDSW"])))
    locked = {
        "clear_iou": winner["clear_iou"],
        "refresh_stride": winner["refresh_stride"],
        "tune_baseline_hota": base_hota,
        "tune_selected": winner,
    }
    (OUT / "locked.json").write_text(json.dumps(locked, indent=2))
    print("LOCKED A2:", locked["clear_iou"], locked["refresh_stride"], "HOTA=", winner["HOTA"], "skip%=", winner["skip_pct"])


def build_mot17_fp16_embeddings(cfg):
    out = RUNS / "mot17_fp16"
    out.mkdir(parents=True, exist_ok=True)
    stamp = out / "ready.json"
    seqs = sequences("MOT17")
    if stamp.exists():
        return seqs

    encoder = FastEncoder("cuda:0", precision="fp16", use_cuda_graph=True)
    cv2.setNumThreads(2)
    thresh = cfg["tracker"]["track_high_thresh"]
    for name, n, first, images in seqs:
        b640, _, _ = original17(name, n, first, cfg)
        f640, f960 = [], []
        b960_chunks = {}
        for lo in range(0, n, CHUNK):
            cnt = min(CHUNK, n - lo)
            b960_chunks[lo], _, o960 = load_chunk(ROOT / f"runs/detector_modes/MOT17/960/{name}_{lo + 1:06}.npz", cnt)
            b960_chunks[(lo, "off")] = o960
        for i in range(n):
            source = images / f"{first + i:06d}.jpg"
            image = cv2.imread(str(source))
            if image is None:
                raise FileNotFoundError(source)
            f640.append(encoder(image, Boxes(b640[i], image.shape[:2]), thresh))
            lo = (i // CHUNK) * CHUNK
            j = i - lo
            o960 = b960_chunks[(lo, "off")]
            det960 = b960_chunks[lo][o960[j]:o960[j + 1]]
            f960.append(encoder(image, Boxes(det960, image.shape[:2]), thresh))
        np.savez(out / f"{name}_640.npz", vectors=np.concatenate(f640),
                 offsets=np.cumsum([0] + [len(x) for x in f640]))
        np.savez(out / f"{name}_960.npz", vectors=np.concatenate(f960),
                 offsets=np.cumsum([0] + [len(x) for x in f960]))
        print("mot17 fp16 embs", name, n, flush=True)
    stamp.write_text(json.dumps({"mot17_fp16": True}))
    return seqs


def run_test_mot17(cfg):
    locked = json.loads((OUT / "locked.json").read_text())
    lock = json.loads((ROOT / "results/association/locked.json").read_text())
    tracker_cfg = dict(cfg, weight=lock["weight"])
    seqs = build_mot17_fp16_embeddings(cfg)
    lengths = {name: n for name, n, _, _ in seqs}
    emb_dir = RUNS / "mot17_fp16"

    variants = [
        ("P3_fp16graph", 0.0, 0, False),
        ("P3_fastcond", locked["clear_iou"], locked["refresh_stride"], True),
    ]
    rows = []
    for mode in MODES:
        for vname, clear_iou, refresh_stride, cond in variants:
            work = RUNS / "test_mot17" / mode / vname
            for name in lengths:
                gt = Path(f"gt/{name}/gt/gt.txt")
                (work / gt).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / "runs/b0/test/all" / gt, work / gt)

            agg = {"eligible": 0, "extracted": 0, "skipped": 0, "frames_zero": 0, "frames": 0}
            for name, n, first, _ in seqs:
                b640, _, _ = original17(name, n, first, cfg)
                with np.load(emb_dir / f"{name}_640.npz", allow_pickle=False) as z640, \
                        np.load(emb_dir / f"{name}_960.npz", allow_pickle=False) as z960:
                    vec640, off640 = z640["vectors"], z640["offsets"]
                    vec960, off960 = z960["vectors"], z960["offsets"]

                tracker = ConditionalCombinedTracker(
                    tracker_cfg, clear_iou=clear_iou, refresh_stride=refresh_stride, conditional=cond
                )
                tracker.policy_name = lock["policy"]
                dest = work / "trackers/P3/data" / f"{name}.txt"
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("w") as stream:
                    for lo in range(0, n, CHUNK):
                        cnt = min(CHUNK, n - lo)
                        b960, _, o960 = load_chunk(
                            ROOT / f"runs/detector_modes/MOT17/960/{name}_{lo + 1:06}.npz", cnt
                        )
                        for j in range(cnt):
                            k = lo + j
                            d640 = b640[k]
                            f640 = vec640[off640[k]:off640[k + 1]]
                            d960 = b960[o960[j]:o960[j + 1]]
                            f960 = vec960[off960[k]:off960[k + 1]]
                            if mode == "global640":
                                det, feat = d640, f640
                            elif mode == "global960":
                                det, feat = d960, f960
                            else:
                                det, feat = fuse_inputs(d640, f640, d960, f960, cfg["max_det"])
                            tracker.features = feat
                            for x, y, r, b, tid, score, *_ in tracker.update(Boxes(det, (1, 1)), None):
                                stream.write(
                                    f"{k + 1},{int(tid)},{x:.4f},{y:.4f},{r - x:.4f},{b - y:.4f},{score:.6f},-1,-1,-1\n"
                                )
                for k in agg:
                    agg[k] += tracker.reid_stats[k]

            skip_pct = round(100.0 * agg["skipped"] / max(1, agg["eligible"]), 2)
            for r in evaluate(work, lengths, "P3"):
                rows.append(dict(
                    dataset="MOT17", mode=mode, method=vname, **r,
                    skip_pct=skip_pct if r["sequence"] == "COMBINED_SEQ" else "",
                    zero_reid_frames=agg["frames_zero"] if r["sequence"] == "COMBINED_SEQ" else "",
                ))
    write(OUT / "mot17_metrics.csv", rows)
    print("Saved", OUT / "mot17_metrics.csv")


def run_test_mot20(cfg):
    locked = json.loads((OUT / "locked.json").read_text())
    lock = json.loads((ROOT / "results/association/locked.json").read_text())
    expected20 = json.loads((ROOT / "results/mot20/cache_sha256.json").read_text())
    tracker_cfg = dict(cfg, weight=lock["weight"])

    # Also verify FP16 CUDA Graph parity on 200 MOT20 sample frames (50 per sequence)
    encoder = FastEncoder("cuda:0", precision="fp16", use_cuda_graph=True)
    thresh = cfg["tracker"]["track_high_thresh"]
    cos_vals = []
    for name, n in MOT20_LENGTHS.items():
        b960, f960, o960 = load_chunk(ROOT / f"runs/detector_modes/MOT20/960/{name}_000001.npz", min(CHUNK, n))
        for j in range(50):
            image = cv2.imread(str(ROOT / f"data/raw/MOT20/train/{name}/img1/{j + 1:06d}.jpg"))
            det = b960[o960[j]:o960[j + 1]]
            ref = f960[o960[j]:o960[j + 1]]
            cand = encoder(image, Boxes(det, image.shape[:2]), thresh)
            mask = det[:, 4] >= thresh
            if mask.any():
                cos_vals.extend(np.sum(ref[mask] * cand[mask], axis=1).tolist())
    print(f"MOT20 200-frame FP16 parity: mean_cos={np.mean(cos_vals):.6f}, min_cos={np.min(cos_vals):.6f}", flush=True)

    rows = []
    for mode in MODES:
        work = RUNS / "test_mot20" / mode / "P3_fastcond"
        for name in MOT20_LENGTHS:
            gt = Path(f"gt/{name}/gt/gt.txt")
            (work / gt).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / "runs/mot20" / gt, work / gt)

        agg = {"eligible": 0, "extracted": 0, "skipped": 0, "frames_zero": 0, "frames": 0}
        for name, n in MOT20_LENGTHS.items():
            tracker = ConditionalCombinedTracker(
                tracker_cfg, clear_iou=locked["clear_iou"],
                refresh_stride=locked["refresh_stride"], conditional=True,
            )
            tracker.policy_name = lock["policy"]
            dest = work / "trackers/P3/data" / f"{name}.txt"
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("w") as stream:
                for lo in range(0, n, CHUNK):
                    cnt = min(CHUNK, n - lo)
                    fn = f"{name}_{lo + 1:06}.npz"
                    prev = MOT20_CACHE640 / fn
                    if digest(prev) != expected20[fn]:
                        raise ValueError(f"MOT20 cache mismatch: {prev}")
                    d640, f640, o640 = load_chunk(prev, cnt)
                    d960, f960, o960 = load_chunk(ROOT / f"runs/detector_modes/MOT20/960/{fn}", cnt)
                    for j in range(cnt):
                        frame = lo + j + 1
                        b640, vec640 = d640[o640[j]:o640[j + 1]], f640[o640[j]:o640[j + 1]]
                        b960, vec960 = d960[o960[j]:o960[j + 1]], f960[o960[j]:o960[j + 1]]
                        if mode == "global640":
                            det, feat = b640, vec640
                        elif mode == "global960":
                            det, feat = b960, vec960
                        else:
                            det, feat = fuse_inputs(b640, vec640, b960, vec960, cfg["max_det"])
                        tracker.features = feat
                        for x, y, r, b, tid, score, *_ in tracker.update(Boxes(det, (1, 1)), None):
                            stream.write(
                                f"{frame},{int(tid)},{x:.4f},{y:.4f},{r - x:.4f},{b - y:.4f},{score:.6f},-1,-1,-1\n"
                            )
            for k in agg:
                agg[k] += tracker.reid_stats[k]
            print("MOT20 fastcond", mode, name, n, flush=True)

        skip_pct = round(100.0 * agg["skipped"] / max(1, agg["eligible"]), 2)
        for r in evaluate(work, MOT20_LENGTHS, "P3"):
            rows.append(dict(
                dataset="MOT20", mode=mode, method="P3_fastcond", **r,
                skip_pct=skip_pct if r["sequence"] == "COMBINED_SEQ" else "",
                zero_reid_frames=agg["frames_zero"] if r["sequence"] == "COMBINED_SEQ" else "",
            ))
    write(OUT / "mot20_metrics.csv", rows)
    print("Saved", OUT / "mot20_metrics.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("tune", "test-mot17", "test-mot20", "all"))
    args = parser.parse_args()
    cfg, _ = configs()
    if args.stage in ("tune", "all"):
        run_tune(cfg)
    if args.stage in ("test-mot17", "all"):
        run_test_mot17(cfg)
    if args.stage in ("test-mot20", "all"):
        run_test_mot20(cfg)


if __name__ == "__main__":
    main()
