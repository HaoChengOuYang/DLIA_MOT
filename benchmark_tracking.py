"""Measure batch-one disk-to-tracks latency with the locked inference pipeline."""
import argparse
import configparser
import csv
import json
from pathlib import Path
from time import perf_counter

from detector_strengthening import merge
from track20 import METHODS, tracker_for
from run_b0 import YOLO, cv2, np, torch
from run_b1 import Boxes, Encoder, digest

MODES = ("global640", "global960", "multiscale")


def detect_frame(detector, image, mode, pred_opts):
    """Run one detector mode on a single frame and return (Boxes, nms_ms)."""
    if mode == "global640":
        pred = detector.predict(image, device=0, verbose=False, imgsz=640, **pred_opts)[0]
        return pred.boxes.cpu().numpy(), 0.0
    if mode == "global960":
        pred = detector.predict(image, device=0, verbose=False, imgsz=960, **pred_opts)[0]
        return pred.boxes.cpu().numpy(), 0.0
    if mode == "multiscale":
        det640 = detector.predict(image, device=0, verbose=False, imgsz=640, **pred_opts)[0].boxes.cpu().numpy().data.copy()
        det960 = detector.predict(image, device=0, verbose=False, imgsz=960, **pred_opts)[0].boxes.cpu().numpy().data.copy()
        nms_start = perf_counter()
        fused = merge([det640, det960], pred_opts["max_det"])
        boxes = Boxes(fused, image.shape[:2])
        return boxes, 1000 * (perf_counter() - nms_start)
    raise ValueError(mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--mode", choices=MODES, default="global640")
    parser.add_argument("--frames", type=int, default=80)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    warmup = 20
    if args.frames < 1 or args.repeat < 1:
        parser.error("frames and repeat must be positive")
    cfg = json.loads(Path("results/association/test_inputs.json").read_text())
    weights = Path("runs/detect/mot17_yolo11s/weights/best.pt")
    if digest(weights) != cfg["weights_sha256"]:
        raise ValueError("Detector checksum mismatch")
    detector = YOLO(str(weights))
    encoder = Encoder("cuda:0") if args.method != "B0" else None
    pred_opts = {k: cfg[k] for k in ("conf", "iou", "classes", "max_det")}
    cv2.setNumThreads(2)
    sync = torch.cuda.synchronize
    rows = []
    for name in ("MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-05-FRCNN"):
        folder = Path("data/raw/MOT17/train") / name
        info = configparser.ConfigParser()
        info.read(folder / "seqinfo.ini")
        length = info["Sequence"].getint("seqLength")
        first = length // 2 + 1
        if first + warmup + args.frames - 1 > length:
            raise ValueError("Benchmark window exceeds test split")
        tracker = tracker_for(args.method)
        for i in range(warmup + args.frames):
            if i == warmup:
                sync()
                torch.cuda.reset_peak_memory_stats()
            frame = first + i
            start = perf_counter()
            image = cv2.imread(str(folder / "img1" / f"{frame:06d}.jpg"))
            if image is None:
                raise ValueError((name, frame))
            decoded = perf_counter()
            boxes, nms_ms = detect_frame(detector, image, args.mode, pred_opts)
            sync()
            detected = perf_counter()
            if encoder:
                tracker.features = encoder(image, boxes, cfg["tracker"]["track_high_thresh"])
                sync()
            encoded = perf_counter()
            tracks = tracker.update(boxes, image)
            done = perf_counter()
            if i >= warmup:
                row = dict(method=args.method, repeat=args.repeat, sequence=name, frame=frame,
                           decode_ms=1000*(decoded-start), yolo_ms=1000*(detected-decoded),
                           osnet_ms=1000*(encoded-detected) if encoder else 0,
                           tracking_ms=1000*(done-encoded), total_ms=1000*(done-start),
                           detections=len(boxes), tracks=len(tracks),
                           peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                           peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                if args.out_dir is not None:
                    row = dict(mode=args.mode, **row, nms_ms=nms_ms)
                rows.append(row)
        print(args.mode, args.method, args.repeat, name, flush=True)
    out = args.out_dir if args.out_dir is not None else Path("results/performance")
    out.mkdir(parents=True, exist_ok=True)
    dest = out / (f"{args.mode}_{args.method}_{args.repeat}.csv"
                  if args.out_dir is not None else f"{args.method}_{args.repeat}.csv")
    with dest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
