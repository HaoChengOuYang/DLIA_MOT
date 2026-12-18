"""Measure batch-one disk-to-tracks latency with the locked inference pipeline."""
import argparse
import configparser
import csv
import json
from pathlib import Path
from time import perf_counter

from track20 import METHODS, tracker_for
from run_b0 import YOLO, cv2, np, torch
from run_b1 import Encoder, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--frames", type=int, default=80)
    parser.add_argument("--repeat", type=int, default=1)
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
                torch.cuda.reset_peak_memory_stats()
            frame = first + i
            start = perf_counter()
            image = cv2.imread(str(folder / "img1" / f"{frame:06d}.jpg"))
            if image is None:
                raise ValueError((name, frame))
            decoded = perf_counter()
            pred = detector.predict(image, device=0, verbose=False,
                                    **{k: cfg[k] for k in ("imgsz", "conf", "iou", "classes", "max_det")})[0]
            boxes = pred.boxes.cpu().numpy()
            sync()
            detected = perf_counter()
            if encoder:
                tracker.features = encoder(image, boxes, cfg["tracker"]["track_high_thresh"])
                sync()
            encoded = perf_counter()
            tracks = tracker.update(boxes, image)
            done = perf_counter()
            if i >= warmup:
                rows.append(dict(method=args.method, repeat=args.repeat, sequence=name, frame=frame,
                                 decode_ms=1000*(decoded-start), yolo_ms=1000*(detected-decoded),
                                 osnet_ms=1000*(encoded-detected) if encoder else 0,
                                 tracking_ms=1000*(done-encoded), total_ms=1000*(done-start),
                                 detections=len(boxes), tracks=len(tracks),
                                 peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                                 peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
        print(args.method, args.repeat, name, flush=True)
    out = Path("results/performance")
    out.mkdir(exist_ok=True)
    with (out / f"{args.method}_{args.repeat}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
