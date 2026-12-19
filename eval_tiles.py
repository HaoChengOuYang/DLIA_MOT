"""Tune tiled YOLO inference, then compare it with a full-image 1280 baseline."""

import gc
import json
import shutil
from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter

from detector_modes import configs, sequences
from detector_strengthening import cv2, merge, np, torch, windows, write_tracks
from eval_b0 import evaluate
from eval_recovery import match
from exp_d_cmc import CMCConditionalTracker, GMC
from fast_reid import FastEncoder
from optimize import write
from run_b0 import YOLO
from run_b1 import ROOT, Boxes, digest


WORK = ROOT / "runs/tiles"
OUT = ROOT / "results/tiles"
WEIGHTS = ROOT / "runs/detect/ch_mot17_yolo11m_960/weights/best.pt"
WEIGHT_SHA = "5928ae237650794c48b2f3fcfb279032a22a7ccaaecd34f20f2652d09b9cd993"
SMALL_HEIGHT = 64
WARMUP = 20


@dataclass(frozen=True)
class Mode:
    columns: int
    rows: int
    overlap: float
    imgsz: int

    @property
    def tag(self):
        if self.columns == 1:
            return f"full_{self.imgsz}"
        return f"grid_{self.columns}x{self.rows}_o{int(self.overlap * 100):02d}"


FULL = Mode(1, 1, 0, 1280)
CANDIDATES = tuple(Mode(columns, 2, overlap, 768)
                   for columns in (2, 3) for overlap in (0.15, 0.25))


def grid(width, height, mode):
    tw = min(width, round(width / (1 + (mode.columns - 1) * (1 - mode.overlap))))
    th = min(height, round(height / (1 + (mode.rows - 1) * (1 - mode.overlap))))
    xs = np.linspace(0, width - tw, mode.columns).round().astype(int)
    ys = np.linspace(0, height - th, mode.rows).round().astype(int)
    return [(x, y, x + tw, y + th) for y in ys for x in xs]


def stitch(boxes, windows, width, height, max_det):
    found = []
    for det, (x, y, right, bottom) in zip(boxes, windows, strict=True):
        keep = np.ones(len(det), dtype=bool)
        # Interior seam boxes have an overlapping view; allow boxes on the image boundary.
        if x > 0:
            keep &= det[:, 0] > 4
        if y > 0:
            keep &= det[:, 1] > 4
        if right < width:
            keep &= det[:, 2] < right - x - 4
        if bottom < height:
            keep &= det[:, 3] < bottom - y - 4
        shifted = det[keep]
        shifted[:, [0, 2]] += x
        shifted[:, [1, 3]] += y
        found.append(shifted)
    return merge(found, max_det)


def predict(yolo, image, mode, options):
    h, w = image.shape[:2]
    args = dict(imgsz=mode.imgsz, device=0, half=True, verbose=False, **options)
    if mode == FULL:
        return yolo.predict(image, **args)[0].boxes.cpu().numpy().data
    regions = grid(w, h, mode)
    crops = [image[y:b, x:r] for x, y, r, b in regions]
    predictions = yolo.predict(crops, **args)
    return stitch([r.boxes.cpu().numpy().data for r in predictions], regions, w, h, options["max_det"])


def recall_counts(rows, det, threshold):
    active = det[det[:, 4] >= threshold]
    small = {int(r[1]) for r in rows if r[5] < SMALL_HEIGHT}
    candidate = [[1, i, x, y, r - x, b - y] for i, (x, y, r, b, _, _) in enumerate(active)]
    matches = match({1: rows}, candidate) if len(rows) and len(candidate) else {}
    return len(small), sum(tid in small for _, tid in matches), len(rows), len(matches), len(active)


def load_gt(path):
    grouped = defaultdict(list)
    for row in np.loadtxt(path, delimiter=",", ndmin=2):
        if row[6] == row[7] == 1 and min(row[4:6]) > 0:
            grouped[int(row[0])].append(row)
    return grouped


def split_inputs(split):
    if split == "tune":
        base = ROOT / "data/raw/MOT17/train"
        return "MOT17", ROOT / "runs/b0/tune/all", [(s, n, f, base / s / "img1") for s, n, f in windows(split)]
    benchmark = "MOT17" if split == "test" else "MOT20"
    source = ROOT / ("runs/b0/test/all" if split == "test" else "runs/mot20")
    return benchmark, source, sequences(benchmark)


def summarize(split, mode, name, frames, counts, timings, alloc, reserved):
    small, hits, gt, matches, detections = map(int, counts)
    det_ms, elapsed = timings.T
    return dict(split=split, mode=mode.tag, sequence=name, frames=frames,
                small_gt=small, small_matched=hits, small_recall_pct=100 * hits / small if small else None,
                gt=gt, matched=matches, detections=detections,
                detector_precision_pct=100 * matches / detections if detections else None,
                measured_frames=len(timings), detector_fps=1 / det_ms.mean(), fps=1 / elapsed.mean(),
                p95_ms=1000 * np.percentile(elapsed, 95), peak_alloc_mib=alloc, peak_reserved_mib=reserved)


def run_mode(split, mode, settings, evaluate_tracks, *, work_root=WORK, detect=predict):
    cfg, assoc, fast, gmc_scale, provenance = settings
    benchmark, source, specs = split_inputs(split)
    lengths = {name: n for name, n, _, _ in specs}
    if sum(lengths.values()) != {"tune": 532, "test": 2659, "mot20": 8931}[split]:
        raise ValueError(f"Unexpected frame count for {split}")
    work = work_root / split / mode.tag
    tracks = work / "trackers/P3/data"
    tracks.mkdir(parents=True, exist_ok=True)
    protocol = dict(**provenance, mode=vars(mode), lengths=lengths, track=evaluate_tracks)
    stamp = work / "protocol.json"
    if stamp.exists():
        existing = json.loads(stamp.read_text())
        # The original runner used this same default detector and tracking loop.
        if detect is predict and existing.get("source_sha256") == "2b37ccbcd5eebe8bd0225228dab906504420ce43941e9cbc926fc53bbe9fdd66":
            protocol["source_sha256"] = existing["source_sha256"]
        if existing != protocol:
            raise ValueError(f"Existing output has different settings: {work}")
    else:
        stamp.write_text(json.dumps(protocol, indent=2))
    yolo = encoder = None
    options = {k: cfg[k] for k in ("conf", "iou", "classes", "max_det")}
    threshold = cfg["tracker"]["track_high_thresh"]
    per_seq, durations, totals = [], [], np.zeros(5, dtype=int)
    for name, n, first, img_dir in specs:
        relative_gt = f"gt/{name}/gt/gt.txt"
        gt_path = source / relative_gt
        if evaluate_tracks:
            (work / relative_gt).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(gt_path, work / relative_gt)
        checkpoint = work / f"{name}.npz"
        if not checkpoint.exists():
            if yolo is None:
                yolo = YOLO(str(WEIGHTS))
                if evaluate_tracks:
                    encoder = FastEncoder("cuda:0", precision="fp16", use_cuda_graph=True)
            print(f"{split}/{mode.tag} {name} ({n} frames)", flush=True)
            grouped = load_gt(gt_path)
            costs, counts = [], np.zeros(5, dtype=int)
            tracker = None
            if evaluate_tracks:
                tracker = CMCConditionalTracker(cfg, **fast, conditional=True,
                                                gmc=GMC(method="sparseOptFlow", downscale=gmc_scale),
                                                extract_fn=lambda indices: encoder(image, boxes, threshold, indices))
                tracker.policy_name = assoc["policy"]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            tmp = tracks / f"{name}.tmp"
            with tmp.open("w") as stream:
                for i in range(n):
                    if i == WARMUP:
                        torch.cuda.reset_peak_memory_stats()
                    started = perf_counter()
                    path = img_dir / f"{first + i:06d}.jpg"
                    image = cv2.imread(str(path))
                    if image is None:
                        raise FileNotFoundError(path)
                    decoded = perf_counter()
                    det = detect(yolo, image, mode, options)
                    torch.cuda.synchronize()
                    detected = perf_counter()
                    if tracker is not None:
                        boxes = Boxes(det, image.shape[:2])
                        output = tracker.update(boxes, image)
                    torch.cuda.synchronize()
                    if i >= WARMUP:
                        costs.append((detected - decoded, perf_counter() - started))
                    if tracker is not None:
                        write_tracks(stream, i + 1, output)
                    counts += recall_counts(grouped[i + 1], det, threshold)
                    if (i + 1) % 250 == 0:
                        print(f"  {i + 1}/{n}", flush=True)
            tmp.replace(tracks / f"{name}.txt")
            temporary = checkpoint.with_suffix(".tmp.npz")
            np.savez(temporary, counts=counts, timings=np.array(costs),
                     alloc=torch.cuda.max_memory_allocated() / 2**20,
                     reserved=torch.cuda.max_memory_reserved() / 2**20)
            temporary.replace(checkpoint)
        if evaluate_tracks and not (tracks / f"{name}.txt").is_file():
            raise FileNotFoundError(tracks / f"{name}.txt")
        with np.load(checkpoint, allow_pickle=False) as saved:
            counts, timings = saved["counts"], saved["timings"]
            if timings.shape != (n - WARMUP, 2) or counts.shape != (5,):
                raise ValueError(f"Invalid sequence result: {checkpoint}")
            per_seq.append(summarize(split, mode, name, n, counts, timings,
                                     float(saved["alloc"]), float(saved["reserved"])))
        totals += counts
        durations.append(timings)
    per_seq.append(summarize(split, mode, "COMBINED_SEQ", sum(lengths.values()), totals,
                             np.concatenate(durations), max(r["peak_alloc_mib"] for r in per_seq),
                             max(r["peak_reserved_mib"] for r in per_seq)))
    del yolo, encoder
    gc.collect()
    torch.cuda.empty_cache()
    metrics = []
    if evaluate_tracks:
        metrics = [dict(split=split, mode=mode.tag, **r) for r in evaluate(work, lengths, "P3", benchmark)]
    print(per_seq[-1], flush=True)
    return per_seq, metrics


def main():
    if not torch.cuda.is_available() or digest(WEIGHTS) != WEIGHT_SHA:
        raise RuntimeError("Expected CUDA and the locked Experiment E YOLO11m checkpoint")
    torch.set_num_threads(1)
    cv2.setNumThreads(2)
    cfg, assoc = configs()
    p3 = json.loads((ROOT / "results/exp_c/locked.json").read_text())["P3_fastcond"]
    fast_lock = json.loads((ROOT / "results/fast_reid/locked.json").read_text())
    gmc_scale = json.loads((ROOT / "results/exp_d/locked.json").read_text())["downscale"]
    cfg["tracker"].update({k: p3[k] for k in ("track_high_thresh", "new_track_thresh")})
    cfg["weight"] = p3["weight"]
    fast = {k: fast_lock[k] for k in ("clear_iou", "refresh_stride")}
    provenance = dict(weights_sha256=WEIGHT_SHA, osnet_sha256=cfg["osnet_sha256"], precision="fp16",
                      tracker=cfg["tracker"], policy=assoc["policy"], reid_weight=cfg["weight"],
                      reid_alpha=cfg["alpha"], gmc_downscale=gmc_scale, fast_reid=fast,
                      detector={k: cfg[k] for k in ("conf", "iou", "classes", "max_det")},
                      small_height=SMALL_HEIGHT, warmup=WARMUP, source_sha256=digest(ROOT / "eval_tiles.py"),
                      device=torch.cuda.get_device_name(), torch=str(torch.__version__))
    settings = cfg, assoc, fast, gmc_scale, provenance
    OUT.mkdir(parents=True, exist_ok=True)
    tune = []
    for mode in (FULL, *CANDIDATES):
        rows, _ = run_mode("tune", mode, settings, False)
        tune.extend(rows)
    candidates = [r for r in tune if r["sequence"] == "COMBINED_SEQ" and r["mode"] != FULL.tag]
    best = max(candidates, key=lambda r: (r["small_recall_pct"], r["detector_precision_pct"], r["detector_fps"]))
    selected = next(m for m in CANDIDATES if m.tag == best["mode"])
    write(OUT / "tune.csv", tune)
    lock = dict(**provenance, mode=vars(selected), tag=selected.tag,
                rule="MOT17 tune: highest small Recall, then detector precision, then detector FPS")
    (OUT / "locked.json").write_text(json.dumps(lock, indent=2) + "\n")
    quality, metrics = [], []
    for split in ("test", "mot20"):
        for mode in (FULL, selected):
            rows, scores = run_mode(split, mode, settings, True)
            quality.extend(rows)
            metrics.extend(scores)
            write(OUT / "recall_performance.csv", quality)
            write(OUT / "trackeval.csv", metrics)


if __name__ == "__main__":
    main()
