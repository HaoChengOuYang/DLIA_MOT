"""Keep full-image detections and add only unmatched small tiled detections."""

import csv
import hashlib
import json
from dataclasses import dataclass
from itertools import product

from eval_tiles import (FULL, OUT as TILE_RESULTS, SMALL_HEIGHT, WARMUP, WEIGHTS,
                        WEIGHT_SHA, Mode, cv2, load_gt, np, predict, recall_counts,
                        run_mode, split_inputs, torch)
from detector_modes import configs
from optimize import write
from run_b0 import YOLO
from run_b1 import ROOT, digest


WORK = ROOT / "runs/tile_fusion"
OUT = ROOT / "results/tile_fusion"
CONTAINMENT = 0.80


@dataclass(frozen=True)
class Gate:
    score: float
    duplicate_iou: float

    @property
    def tag(self):
        return f"fusion_s{self.score:.2f}_iou{self.duplicate_iou:.2f}"


GATES = tuple(Gate(*p) for p in product((0.45, 0.55, 0.65), (0.20, 0.35, 0.50)))


def supplement(full, tiled, gate, limit):
    """Preserve all full-image boxes and fill only unused detection slots."""
    slots = limit - len(full)
    tile_size = tiled[:, 2:4] - tiled[:, :2]
    eligible = (np.all(tile_size > 0, axis=1) & (tile_size[:, 1] < SMALL_HEIGHT)
                & (tiled[:, 4] >= gate.score))
    tiled = tiled[eligible].astype(np.float32, copy=False)
    if slots <= 0 or not len(tiled):
        return full
    if len(full):
        primary = full.astype(np.float32, copy=False)
        start = np.maximum(tiled[:, None, :2], primary[None, :, :2])
        end = np.minimum(tiled[:, None, 2:4], primary[None, :, 2:4])
        overlap = np.maximum(end - start, 0).prod(axis=2)
        tile_area = np.prod(tiled[:, 2:4] - tiled[:, :2], axis=1)[:, None]
        full_area = np.maximum(primary[:, 2:4] - primary[:, :2], 0).prod(axis=1)
        iou = overlap / (tile_area + full_area - overlap)
        tiled = tiled[~np.any((iou >= gate.duplicate_iou) | (overlap >= CONTAINMENT * tile_area), axis=1)]
    ranked = np.argsort(-tiled[:, 4], kind="stable")[:slots]
    return np.concatenate((full, tiled[ranked]))


def tune(tile_mode, options, threshold):
    yolo = YOLO(str(WEIGHTS))
    benchmark, source, specs = split_inputs("tune")
    if benchmark != "MOT17" or sum(n for _, n, _, _ in specs) != 532:
        raise ValueError("Expected complete MOT17 tune")
    counts = {None: np.zeros(5, dtype=int), **{gate: np.zeros(5, dtype=int) for gate in GATES}}
    rows = []
    for name, n, first, images in specs:
        print(f"tune/full and tiles {name} ({n} frames)", flush=True)
        gt = load_gt(source / "gt" / name / "gt/gt.txt")
        per_sequence = {gate: np.zeros(5, dtype=int) for gate in counts}
        for i in range(n):
            path = images / f"{first + i:06d}.jpg"
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(path)
            full = predict(yolo, image, FULL, options)
            tiled = predict(yolo, image, tile_mode, options)
            per_sequence[None] += recall_counts(gt[i + 1], full, threshold)
            for gate in GATES:
                fused = supplement(full, tiled, gate, options["max_det"])
                per_sequence[gate] += recall_counts(gt[i + 1], fused, threshold)
        for gate, values in per_sequence.items():
            counts[gate] += values
            rows.append(tune_row(name, gate, values))
    rows.extend(tune_row("COMBINED_SEQ", gate, values) for gate, values in counts.items())
    return rows


def tune_row(seq, gate, counts):
    small, hits, gt, matched, emitted = map(int, counts)
    return dict(sequence=seq, mode=gate.tag if gate else FULL.tag, min_score=gate.score if gate else None,
                duplicate_iou=gate.duplicate_iou if gate else None, small_gt=small, small_matched=hits,
                small_recall_pct=100 * hits / small if small else None,
                gt=gt, matched=matched, detections=emitted,
                detector_precision_pct=100 * matched / emitted if emitted else None)


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def text_digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def settings(tile_lock, options):
    cfg, assoc = configs()
    choice = json.loads((ROOT / "results/exp_c/locked.json").read_text())["P3_fastcond"]
    fast_lock = json.loads((ROOT / "results/fast_reid/locked.json").read_text())
    downscale = json.loads((ROOT / "results/exp_d/locked.json").read_text())["downscale"]
    cfg["tracker"].update({k: choice[k] for k in ("track_high_thresh", "new_track_thresh")})
    cfg["weight"] = choice["weight"]
    fast = {k: fast_lock[k] for k in ("clear_iou", "refresh_stride")}
    shared = dict(weights_sha256=WEIGHT_SHA, osnet_sha256=cfg["osnet_sha256"], precision="fp16",
                  tracker=cfg["tracker"], policy=assoc["policy"], reid_weight=cfg["weight"],
                  reid_alpha=cfg["alpha"], gmc_downscale=downscale, fast_reid=fast,
                  detector={k: cfg[k] for k in options}, small_height=SMALL_HEIGHT,
                  warmup=WARMUP, device=torch.cuda.get_device_name(), torch=str(torch.__version__))
    if any(tile_lock[k] != v for k, v in shared.items()):
        raise ValueError("Full-image and fusion protocols disagree")
    return cfg, assoc, fast, downscale, shared


def main():
    if not torch.cuda.is_available() or digest(WEIGHTS) != WEIGHT_SHA:
        raise RuntimeError("Expected CUDA and the locked Experiment E YOLO11m checkpoint")
    torch.set_num_threads(1)
    cv2.setNumThreads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    tile_lock = json.loads((TILE_RESULTS / "locked.json").read_text())
    tile_mode = Mode(**tile_lock["mode"])
    options = tile_lock["detector"]
    cfg, assoc, fast, downscale, shared = settings(tile_lock, options)
    protocol = dict(**shared, tile_mode=vars(tile_mode), contained_fraction=CONTAINMENT,
                    full_max_retained=True, source_sha256=text_digest(ROOT / "eval_tile_fusion.py"),
                    evaluator_sha256=text_digest(ROOT / "eval_tiles.py"))
    lock_path, tune_path = OUT / "locked.json", OUT / "tune.csv"
    if lock_path.exists():
        locked = json.loads(lock_path.read_text())
        if any(locked[k] != v for k, v in protocol.items()) or text_digest(tune_path) != locked["tune_sha256"]:
            raise ValueError("The saved tune lock has different inputs")
        selected = Gate(**locked["gate"])
    else:
        rows = tune(tile_mode, options, cfg["tracker"]["track_high_thresh"])
        all_rows = [r for r in rows if r["sequence"] == "COMBINED_SEQ"]
        previous = next(r for r in read(TILE_RESULTS / "tune.csv")
                        if r["sequence"] == "COMBINED_SEQ" and r["mode"] == FULL.tag)
        new_base = next(r for r in all_rows if r["mode"] == FULL.tag)
        if any(int(previous[k]) != new_base[k] for k in ("small_gt", "small_matched", "gt", "matched", "detections")):
            raise RuntimeError("Full-image tune counts differ from the baseline")
        best = max((r for r in all_rows if r["mode"] != FULL.tag),
                   key=lambda r: (r["small_matched"], r["detector_precision_pct"],
                                  r["min_score"], -r["duplicate_iou"]))
        selected = Gate(best["min_score"], best["duplicate_iou"])
        write(tune_path, rows)
        locked = dict(**protocol, gate=vars(selected), tune_sha256=text_digest(tune_path),
                      rule="MOT17 tune: maximize small Recall, then precision, then stricter gates")
        lock_path.write_text(json.dumps(locked, indent=2) + "\n")
    print(f"Locked {selected.tag}", flush=True)
    torch.cuda.empty_cache()

    def detect(yolo, image, gate, args):
        full = predict(yolo, image, FULL, args)
        if len(full) >= args["max_det"]:
            return full
        tiles = predict(yolo, image, tile_mode, args)
        return supplement(full, tiles, gate, args["max_det"])

    baseline_quality, baseline_scores = [read(TILE_RESULTS / f) for f in ("recall_performance.csv", "trackeval.csv")]
    quality, scores = [], []
    for split in ("test", "mot20"):
        _, _, specs = split_inputs(split)
        expected = {n: frames for n, frames, _, _ in specs}
        for archived in (baseline_quality, baseline_scores):
            reference = {r["sequence"]: int(r["frames"]) for r in archived
                         if r["split"] == split and r["mode"] == FULL.tag and r["sequence"] != "COMBINED_SEQ"}
            if reference != expected:
                raise ValueError(f"Incomplete archived full-image baseline for {split}")
        observed, evaluated = run_mode(split, selected, (cfg, assoc, fast, downscale, protocol),
                                       True, work_root=WORK, detect=detect)
        quality.extend(r for r in baseline_quality if r["split"] == split and r["mode"] == FULL.tag)
        quality.extend(observed)
        scores.extend(r for r in baseline_scores if r["split"] == split and r["mode"] == FULL.tag)
        scores.extend(evaluated)
        write(OUT / "recall_performance.csv", quality)
        write(OUT / "trackeval.csv", scores)


if __name__ == "__main__":
    main()
