"""v2 detector scoring (TrackEval-consistent ignores), inference-mode lock and v2 caching.

  python detector_v2.py score  --weights W --split tune|test [--modes global640 global960 multiscale] [--tag T]
  python detector_v2.py select --weights W
  python detector_v2.py cache  --weights W --mode M --split tune|test --out DIR
"""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from cache_v2 import MOT17, SequenceData, digest, save_sequence, seq_fps, write_manifest
from prepare_mot17 import SEQUENCES, parse_seqinfo
from run_b0 import bounds

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/v2/detector"
MODES = ("global640", "global960", "multiscale")
DISTRACTOR_CLASSES = {2, 7, 8, 12}
OPTIONS = dict(conf=.1, iou=.7, classes=[0], max_det=300)
HIGH = .25  # candidate threshold for scoring and the OSNet encoding threshold


def iou_matrix(a, b):
    """IoU between xyxy arrays a (n,4) and b (m,4)."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(axis=2)
    area = lambda x: np.clip(x[:, 2:] - x[:, :2], 0, None).prod(axis=1)
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-9)


def score_frame(gt_rows, dets, iou=.5):
    """(tp, fp, ignored) like TrackEval MOT17 preprocessing: a detection matched to a
    distractor class or a zero-marked box is ignored; positives are class 1 with flag 1."""
    if not len(dets):
        return 0, 0, 0
    if not len(gt_rows):
        return 0, len(dets), 0
    gt_xyxy = np.c_[gt_rows[:, 2:4], gt_rows[:, 2:4] + gt_rows[:, 4:6]]
    scores = iou_matrix(gt_xyxy, np.asarray(dets)[:, :4])
    scores = np.where(scores >= iou - 1e-9, scores, 0.)
    tp = ignored = 0
    for i, j in zip(*linear_sum_assignment(scores, maximize=True)):
        if scores[i, j] <= 0:
            continue
        flag, cls = int(gt_rows[i, 6]), int(gt_rows[i, 7])
        if cls == 1 and flag == 1:
            tp += 1
        elif cls in DISTRACTOR_CLASSES or (cls == 1 and flag == 0):
            ignored += 1
    matched = tp + ignored
    return tp, len(dets) - matched, ignored


def split_frames(split):
    """(name, first, last, fps) per sequence for the fixed 40/10/50 split."""
    for name in SEQUENCES:
        n = parse_seqinfo(MOT17 / name)[0]
        first, last = bounds(n, split)
        yield name, first, last, seq_fps(MOT17 / name)


def gt_by_frame(name):
    rows = np.loadtxt(MOT17 / name / "gt/gt.txt", delimiter=",", ndmin=2)
    return {int(f): rows[rows[:, 0] == f] for f in np.unique(rows[:, 0])}


class WeightsDetector:
    """detector_strengthening.Detector inference for any checkpoint."""

    def __init__(self, weights):
        from detector_strengthening import Detector
        from ultralytics import YOLO
        self.inner = Detector.__new__(Detector)
        self.inner.yolo = YOLO(str(weights))
        self.inner.options = dict(OPTIONS)
        self.sha256 = digest(weights)

    def detect(self, image, mode):
        boxes, elapsed = self.inner.variants(image, (mode,))[mode]
        return np.asarray(boxes, np.float32).reshape(-1, 6), elapsed


def score(weights, split, modes, tag):
    detector = WeightsDetector(weights)
    rows = []
    for name, first, last, _ in split_frames(split):
        gt = gt_by_frame(name)
        totals = {m: [0, 0, 0, 0, 0.] for m in modes}  # tp, fp, ignored, positives, seconds
        for frame in range(first, last + 1):
            image = cv2.imread(str(MOT17 / name / "img1" / f"{frame:06d}.jpg"))
            rows_f = gt.get(frame, np.zeros((0, 9)))
            positives = int(((rows_f[:, 6] == 1) & (rows_f[:, 7] == 1)).sum())
            for m in modes:
                boxes, elapsed = detector.detect(image, m)
                tp, fp, ign = score_frame(rows_f, boxes[boxes[:, 4] >= HIGH])
                t = totals[m]
                t[0] += tp; t[1] += fp; t[2] += ign; t[3] += positives; t[4] += elapsed
        frames = last - first + 1
        rows += [row(tag, split, m, name, frames, *totals[m]) for m in modes]
        print(name, [(r["mode"], round(r["f1"], 2)) for r in rows[-len(modes):]], flush=True)
    for m in modes:
        sel = [r for r in rows if r["mode"] == m and r["sequence"] != "COMBINED"]
        keys = ("tp", "fp", "ignored", "positives")
        frames = sum(r["frames"] for r in sel)
        seconds = sum(r["ms"] * r["frames"] for r in sel) / 1000
        rows.append(row(tag, split, m, "COMBINED", frames, *[sum(r[k] for r in sel) for k in keys], seconds))
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"score_{tag}_{split}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return [r for r in rows if r["sequence"] == "COMBINED"], detector.sha256


def row(tag, split, mode, name, frames, tp, fp, ign, positives, seconds):
    return dict(tag=tag, split=split, mode=mode, sequence=name, frames=frames, tp=tp, fp=fp, ignored=ign,
                positives=positives, precision=100 * tp / max(1, tp + fp), recall=100 * tp / max(1, positives),
                f1=200 * tp / max(1, 2 * tp + fp + (positives - tp)), ms=1000 * seconds / max(1, frames))


def select(weights):
    combined, sha = score(weights, "tune", MODES, "select")
    best = max(combined, key=lambda r: (r["f1"], r["recall"], -r["ms"]))
    lock = dict(mode=best["mode"], weights_sha256=sha, selector="Tune candidate F1 at conf>=0.25, IoU 0.50, "
                "TrackEval-consistent ignores", options=OPTIONS, fusion_nms=.55, candidates=combined)
    (OUT / "mode_locked.json").write_text(json.dumps(lock, indent=2))
    print("LOCK", best)


def cache(weights, mode, split, out):
    from run_b1 import SHA, Boxes, Encoder
    detector, encoder = WeightsDetector(weights), Encoder("cuda:0")
    seqs = {}
    for name, first, last, fps in split_frames(split):
        boxes, feats = [], []
        for frame in range(first, last + 1):
            image = cv2.imread(str(MOT17 / name / "img1" / f"{frame:06d}.jpg"))
            if image is None:
                raise FileNotFoundError((name, frame))
            found, _ = detector.detect(image, mode)
            boxes.append(found)
            feats.append(encoder(image, Boxes(found, image.shape[:2]), HIGH))
        seqs[name] = SequenceData(name, fps, first, boxes, feats)
        save_sequence(out, seqs[name])
        print(name, len(boxes), flush=True)
    write_manifest(out, seqs, dict(source=f"detector_v2 {split}", weights_sha256=detector.sha256, mode=mode,
                                   options=OPTIONS, osnet_sha256=SHA, encode_threshold=HIGH))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["score", "select", "cache"])
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--split", choices=["tune", "test"], default="tune")
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "score":
        score(args.weights, args.split, args.modes, args.tag or args.weights.parent.parent.name)
    elif args.command == "select":
        select(args.weights)
    else:
        if not (args.mode and args.out):
            parser.error("cache needs --mode and --out")
        cache(args.weights, args.mode, args.split, args.out)


if __name__ == "__main__":
    main()
