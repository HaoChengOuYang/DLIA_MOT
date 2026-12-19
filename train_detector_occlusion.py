"""Matched-budget test of visibility-weighted sampling for YOLO11m."""
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from eval_detector_nms import OUT, OPTIONS
from eval_recovery import match
from eval_tile_fusion import settings, text_digest
from eval_tiles import FULL, WEIGHTS, WEIGHT_SHA, cv2, load_gt, predict, run_mode, split_inputs, torch
from optimize import write
from run_b0 import YOLO
from run_b1 import ROOT, digest


WORK = ROOT / "runs/detector_occlusion"
SEED = 42
SAMPLES = 256
EPOCHS = 2


def training_lists():
    mix = ROOT / "data/crowdhuman_yolo/stage2_mix_train.txt"
    paths = [Path(p) for p in mix.read_text().splitlines() if p.strip()]
    mot = sorted(p for p in paths if p.parent.parent.parent.name == "mot17_yolo")
    ch = sorted(set(paths) - set(mot))
    _, _, specs = split_inputs("tune")
    starts = {name: first for name, _, first, _ in specs}
    gt = {name: load_gt(images.parent / "gt/gt.txt") for name, _, _, images in specs}
    heavy = []
    for path in mot:
        name, frame = path.stem.rsplit("_", 1)
        frame = int(frame)
        if not 1 <= frame < starts[name]:
            raise ValueError(f"Training image outside first 40%: {path}")
        heavy.append(sum(row[8] < .25 for row in gt[name][frame]))
    if not any(heavy) or min(len(mot), len(ch)) < SAMPLES:
        raise ValueError("Missing mixed training data or visibility labels")
    rng = np.random.default_rng(SEED)
    shared = [ch[i] for i in rng.choice(len(ch), SAMPLES, replace=False)]
    weights = 1 + 3 * (np.array(heavy) > 0)
    variants = {}
    for name, prob in (("uniform", None), ("heavy", weights / weights.sum())):
        indices = np.random.default_rng(SEED).choice(len(mot), SAMPLES, replace=False, p=prob)
        if any(not p.is_file() for p in [*shared, *(mot[i] for i in indices)]):
            raise FileNotFoundError("Missing images in the Stage 2 list")
        txt = WORK / f"{name}.txt"
        txt.write_text("\n".join(p.as_posix() for p in [*(mot[i] for i in indices), *shared]) + "\n")
        data = WORK / f"{name}.yaml"
        data.write_text(yaml.safe_dump(dict(train=txt.as_posix(),
                    val=(ROOT / "data/mot17_yolo/images/tune").as_posix(), names={0: "person"})))
        variants[name] = dict(data=data.relative_to(ROOT).as_posix(), manifest_sha256=text_digest(txt),
                              heavy_frames=int(sum(heavy[i] > 0 for i in indices)),
                              heavy_boxes=sum(int(heavy[i]) for i in indices))
    return variants


def detector_tune(model):
    _, source, specs = split_inputs("tune")
    counts = np.zeros(4, dtype=int)
    for name, n, first, directory in specs:
        gt = load_gt(source / "gt" / name / "gt/gt.txt")
        for i in range(n):
            path = directory / f"{first+i:06d}.jpg"
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(path)
            det = predict(model, image, FULL, OPTIONS)
            det = det[det[:, 4] >= .45]
            rows = gt[i+1]
            small_visibility = {int(r[1]) for r in rows if r[8] < .25}
            boxes = [[1, j, x, y, r-x, b-y] for j, (x, y, r, b, _, _) in enumerate(det)]
            hits = match({1: rows}, boxes) if len(rows) else {}
            counts += (len(small_visibility), sum(tid in small_visibility for _, tid in hits),
                       len(det) - len(hits), len(det))
    gt_count, hits, fp, detections = map(int, counts)
    return dict(heavy_gt=gt_count, heavy_matched=hits, heavy_recall=100*hits/gt_count, fp=fp, detections=detections)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if digest(WEIGHTS) != WEIGHT_SHA:
        raise ValueError("Wrong starting weights")
    torch.set_num_threads(1)
    cv2.setNumThreads(2)
    lock = json.loads((ROOT / "results/tile_fusion/locked.json").read_text())
    cfg, assoc, fast, downscale, shared = settings(lock, OPTIONS)
    variants = training_lists()
    assert variants["heavy"]["heavy_frames"] > variants["uniform"]["heavy_frames"]
    params = dict(imgsz=1280, epochs=EPOCHS, batch=2, nbs=32, lr0=.0005, lrf=.05,
                  cos_lr=True, amp=True, workers=0, device=0, seed=SEED, close_mosaic=0,
                  save=True, plots=False, cache=False, verbose=False)
    (OUT / "training_protocol.json").write_text(json.dumps(dict(start_sha256=WEIGHT_SHA, seed=SEED,
                    samples_per_domain=SAMPLES, arms=variants, train=params), indent=2) + "\n")
    detector, tracking = [], []
    for name, variant in variants.items():
        ckpt = WORK / name / "weights/last.pt"
        if not ckpt.exists():
            YOLO(str(WEIGHTS)).train(data=str(ROOT / variant["data"]), project=str(WORK), name=name,
                                     exist_ok=True, **params)
        if len((WORK / name / "results.csv").read_text().splitlines()) != EPOCHS + 1:
            raise ValueError(f"Incomplete training: {name}")
        model = YOLO(str(ckpt))
        sha = digest(ckpt)
        detector.append(dict(arm=name, weights_sha256=sha, **detector_tune(model)))
        write(OUT / "sampling_detector.csv", detector)
        _, scores = run_mode("tune", FULL, (cfg, assoc, fast, downscale, dict(**shared, arm=name,
                                trained_sha256=sha)), True, work_root=WORK / name / "evaluation",
                             detect=lambda _, image, mode, options: predict(model, image, mode, options))
        tracking.extend(with_deta(name, scores))
        write(OUT / "sampling_trackeval.csv", tracking)
        del model
        torch.cuda.empty_cache()


def with_deta(name, scores):
    path = WORK / name / "evaluation/tune/full_1280/evaluation/P3/pedestrian_detailed.csv"
    with path.open(newline="") as stream:
        detail = {row["seq"]: float(row["DetA___AUC"]) * 100 for row in csv.DictReader(stream)}
    for row in scores:
        sequence = row["sequence"]
        yield dict(arm=name, **row, DetA=round(detail["COMBINED" if sequence == "COMBINED_SEQ" else sequence], 4))


if __name__ == "__main__":
    main()
