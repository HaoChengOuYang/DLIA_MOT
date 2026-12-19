"""Replay lower detector and ByteTrack thresholds on shared YOLO11m caches."""
import csv
import json
import shutil
from contextlib import ExitStack
from itertools import product

import numpy as np

from detector_modes import CHUNK, load_chunk
from eval_b0 import evaluate
from eval_recovery import match
from eval_tile_fusion import settings
from eval_tiles import FULL, WEIGHTS, WEIGHT_SHA, cv2, load_gt, predict, split_inputs, torch, write_tracks
from exp_d_cmc import CMCConditionalTracker, GMC
from fast_reid import FastEncoder
from optimize import write
from run_b0 import YOLO
from run_b1 import ROOT, Boxes, digest


WORK = ROOT / "runs/low_score_recovery"
OUT = ROOT / "results/low_score_recovery"
LEVELS = (.02, .05, .10)
BASE = .10
EXPECTED = {"tune": 532, "test": 2659, "mot20": 8931}


def above_detector(scores, threshold):
    # The locked FP16 YOLO predictor compares its confidence in half precision.
    return scores.astype(np.float16) > np.float16(threshold)


def gt_counts(rows, tracks):
    heavy = {int(r[1]) for r in rows if r[8] < .25}
    candidates = [[1, i, x, y, r-x, b-y] for i, (x, y, r, b, *_) in enumerate(tracks)]
    found = match({1: rows}, candidates) if len(rows) and candidates else {}
    return (len(heavy), sum(tid in heavy for _, tid in found), len(candidates) - len(found))


def run(split, levels, cfg, assoc, fast, downscale, protocol, *, position_tracker=None, appearance_tracker=None,
        appearance_sweep=None):
    benchmark, source, specs = split_inputs(split)
    lengths = {name: n for name, n, _, _ in specs}
    assert sum(lengths.values()) == EXPECTED[split]
    directory = WORK / split
    directory.mkdir(parents=True, exist_ok=True)
    stamp = directory / "protocol.json"
    if stamp.exists() and json.loads(stamp.read_text()) != protocol:
        raise ValueError(f"Cached settings differ for {split}")
    stamp.write_text(json.dumps(protocol, indent=2) + "\n")
    replays = sorted({(max(pair), "replay") for pair in levels})
    if position_tracker is not None:
        replays.append((min(LEVELS), "position"))
    if appearance_tracker is not None:
        replays.append((min(LEVELS), "appearance"))
    classes = dict(replay=CMCConditionalTracker, position=position_tracker, appearance=appearance_tracker)
    gates = {}
    for key, tracker_class in (appearance_sweep or {}).items():
        position, cosine = key if isinstance(key, tuple) else (None, key)
        kind = f"appearance_{cosine:.3f}" if position is None else f"appearance_p{position:.4f}_{cosine:.3f}"
        gates[kind] = (position, cosine)
        classes[kind] = tracker_class
        replays.append((min(LEVELS), kind))
    work = {(th, kind): directory / f"{kind}_{th:.2f}" for th, kind in replays}
    has_appearance = appearance_tracker is not None or bool(gates)
    options = {**protocol["detector"], "conf": min(LEVELS)}
    high = cfg["tracker"]["track_high_thresh"]
    yolo = encoder = None
    statistics = {key: {} for key in replays}
    for name, n, first, images in specs:
        print(f"{split} {name}: {n} frames", flush=True)
        rel_gt = f"gt/{name}/gt/gt.txt"
        ground_truth = load_gt(source / rel_gt)
        trackers = {}
        for key in replays:
            th, kind = key
            gt_dest = work[key] / rel_gt
            gt_dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / rel_gt, gt_dest)
            locked = dict(cfg, tracker={**cfg["tracker"], "track_low_thresh": th})
            trackers[key] = classes[kind](locked, **fast, conditional=True)
            trackers[key].policy_name = assoc["policy"]
            statistics[key][name] = np.zeros(3, dtype=int)

        chunks = [directory / f"{name}_{lo+1:06}.npz" for lo in range(0, n, CHUNK)]
        # Camera compensation is stateful. Rebuild the sequence if any chunk is missing.
        rebuild = not all(path.is_file() for path in chunks)
        if rebuild:
            if yolo is None:
                yolo = YOLO(str(WEIGHTS))
            if encoder is None:
                encoder = FastEncoder("cuda:0", precision="fp16", use_cuda_graph=True)
            gmc = GMC(method="sparseOptFlow", downscale=downscale)
        with ExitStack() as stack:
            streams = {}
            for key in replays:
                target = work[key] / "trackers/P3/data" / f"{name}.txt"
                target.parent.mkdir(parents=True, exist_ok=True)
                streams[key] = stack.enter_context(target.open("w"))
            for lo, path in zip(range(0, n, CHUNK), chunks, strict=True):
                size = min(CHUNK, n - lo)
                if rebuild:
                    dets, vecs, transforms = [], [], []
                    for i in range(lo, lo + size):
                        image_path = images / f"{first+i:06d}.jpg"
                        image = cv2.imread(str(image_path))
                        if image is None:
                            raise FileNotFoundError(image_path)
                        det = predict(yolo, image, FULL, options).astype(np.float32)
                        dets.append(det)
                        vecs.append(encoder(image, Boxes(det, image.shape[:2]), high))
                        transforms.append(gmc.apply(image, det[det[:, 4] >= high, :4]))
                    tmp = path.with_suffix(".tmp.npz")
                    np.savez_compressed(tmp, boxes=np.concatenate(dets), vectors=np.concatenate(vecs),
                                        offsets=np.cumsum([0, *map(len, dets)]), warps=np.stack(transforms))
                    tmp.replace(path)
                boxes, vectors, offsets = load_chunk(path, size)
                with np.load(path, allow_pickle=False) as stored:
                    warps = stored["warps"]
                if warps.shape != (size, 2, 3) or not np.isfinite(warps).all():
                    raise ValueError(f"Invalid camera transforms: {path}")
                appearance_vectors = None
                if has_appearance:
                    sidecar = path.with_suffix(".osnet_low.npz")
                    cache_sha = digest(path)
                    if not sidecar.exists() or not low_features_match(sidecar, cache_sha):
                        if encoder is None:
                            encoder = FastEncoder("cuda:0", precision="fp16", use_cuda_graph=True)
                        save_low_features(sidecar, cache_sha, encoder, images, first + lo, boxes, offsets)
                    with np.load(sidecar, allow_pickle=False) as stored:
                        low_idx, low_vectors = stored["indices"], stored["vectors"]
                    expected_idx = np.flatnonzero(boxes[:, 4] <= BASE)
                    if (not np.array_equal(low_idx, expected_idx) or low_vectors.shape != (len(low_idx), 512)
                            or not np.isfinite(low_vectors).all()):
                        raise ValueError(f"Invalid low-score OSNet vectors: {sidecar}")
                    appearance_vectors = vectors.copy()
                    appearance_vectors[low_idx] = low_vectors
                for i, warp in enumerate(warps):
                    frame = lo + i + 1
                    part = slice(offsets[i], offsets[i+1])
                    frame_boxes, frame_vectors = boxes[part], vectors[part]
                    for key, tracker in trackers.items():
                        th, kind = key
                        keep = above_detector(frame_boxes[:, 4], th) & (frame_boxes[:, 4] > th)
                        features = appearance_vectors[part] if kind.startswith("appearance") else frame_vectors
                        tracker.features = features[keep]
                        tracker.current_warp = warp
                        tracks = tracker.update(Boxes(frame_boxes[keep], (1, 1)), None)
                        write_tracks(streams[key], frame, tracks)
                        statistics[key][name] += gt_counts(ground_truth[frame], tracks)
                print(f"  {lo+size}/{n}", flush=True)
    del yolo, encoder
    torch.cuda.empty_cache()
    scored = {}
    for th, path in work.items():
        rows = evaluate(path, lengths, "P3", benchmark)
        with (path / "evaluation/P3/pedestrian_detailed.csv").open(newline="") as stream:
            deta = {r["seq"]: float(r["DetA___AUC"]) * 100 for r in csv.DictReader(stream)}
        statistics[th]["COMBINED_SEQ"] = np.sum(list(statistics[th].values()), axis=0)
        scored[th] = []
        for row in rows:
            sequence = row["sequence"]
            gt, hits, fp = map(int, statistics[th][sequence])
            scored[th].append(dict(**row, DetA=round(deta["COMBINED" if sequence == "COMBINED_SEQ" else sequence], 4),
                                  heavy_gt=gt, heavy_matched=hits, heavy_recall_pct=round(100*hits/gt, 6) if gt else None,
                                  unmatched_tracks=fp))
    if position_tracker is None and not has_appearance:
        return [dict(split=split, detector_conf=d, track_low_thresh=l, effective_low=max(d,l), **row)
                for d, l in levels for row in scored[max(d,l), "replay"]]
    return [dict(split=split, effective_low=th, position_gate=kind != "replay",
                 **({"appearance_gate": kind.startswith("appearance")} if has_appearance else {}),
                 **({"cosine_min": gates.get(kind, (None, None))[1]} if appearance_sweep is not None else {}),
                 **({"position_max": gates.get(kind, (None, None))[0]}
                    if any(p is not None for p, _ in gates.values()) else {}), **row)
            for (th, kind), scores in scored.items() for row in scores]


def low_features_match(sidecar, cache_sha):
    with np.load(sidecar, allow_pickle=False) as stored:
        return str(stored["cache_sha"]) == cache_sha


def save_low_features(path, cache_sha, encoder, images, first, boxes, offsets):
    indices, vectors = [], []
    for i, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        det = boxes[start:end]
        selected = np.flatnonzero(det[:, 4] <= BASE)
        if not len(selected):
            continue
        image_path = images / f"{first+i:06d}.jpg"
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)
        features = encoder(image, Boxes(det, image.shape[:2]), BASE, indices=selected)
        indices.append(start + selected)
        vectors.append(features[selected])
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, cache_sha=cache_sha,
                        indices=np.concatenate(indices) if indices else np.empty(0, dtype=int),
                        vectors=np.concatenate(vectors) if vectors else np.empty((0, 512), dtype=np.float32))
    tmp.replace(path)


def main():
    if digest(WEIGHTS) != WEIGHT_SHA:
        raise ValueError("Wrong YOLO11m checkpoint")
    torch.set_num_threads(1)
    cv2.setNumThreads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    lock = json.loads((ROOT / "results/tile_fusion/locked.json").read_text())
    cfg, assoc, fast, downscale, shared = settings(lock, lock["detector"])
    protocol = dict(**shared, cached_detector_floor=min(LEVELS), nms=lock["detector"]["iou"],
                    tracker_low_candidates=list(LEVELS), detector_candidates=list(LEVELS),
                    rule="tune: HOTA +0.05 or better, DetA nondecreasing, heavy Recall higher, CLEAR FP at most +10%")
    tune = run("tune", tuple(product(LEVELS, repeat=2)), cfg, assoc, fast, downscale, protocol)
    write(OUT / "tune.csv", tune)
    combined = [r for r in tune if r["sequence"] == "COMBINED_SEQ"]
    base = next(r for r in combined if r["detector_conf"] == r["track_low_thresh"] == BASE)
    passed = [r for r in combined if r["HOTA"] >= base["HOTA"] + .05 and r["DetA"] >= base["DetA"]
              and r["heavy_matched"] > base["heavy_matched"] and r["CLR_FP"] <= base["CLR_FP"] * 1.10]
    best = max(passed, key=lambda r: (r["HOTA"], r["heavy_matched"], -r["CLR_FP"],
                                     r["detector_conf"], r["track_low_thresh"]), default=None)
    (OUT / "locked.json").write_text(json.dumps(dict(**protocol, baseline=base, selected=best), indent=2) + "\n")
    if best:
        arms = ((BASE, BASE), (best["detector_conf"], best["track_low_thresh"]))
        scores = []
        for split in ("test", "mot20"):
            scores.extend(run(split, arms, cfg, assoc, fast, downscale, protocol))
            write(OUT / "heldout.csv", scores)


if __name__ == "__main__":
    main()
