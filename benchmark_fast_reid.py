"""Measure matched disk-to-tracks FPS and VRAM for FastEncoder (A1) and Conditional P3 (A2)."""
import argparse
import configparser
import csv
import json
from pathlib import Path
from time import perf_counter

from benchmark_tracking import MODES, detect_frame
from fast_reid import FastEncoder, fast_tracker_for
from run_b0 import YOLO, cv2, torch
from run_b1 import digest
from track20 import tracker_for

VARIANTS = ("P3_fp16graph", "P3_fastcond")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("--mode", choices=MODES, default="multiscale")
    parser.add_argument("--frames", type=int, default=80)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=Path("results/fast_reid/performance"))
    args = parser.parse_args()

    warmup = 20
    if args.frames < 1 or args.repeat < 1:
        parser.error("frames and repeat must be positive")
    cfg = json.loads(Path("results/association/test_inputs.json").read_text())
    weights = Path("runs/detect/mot17_yolo11s/weights/best.pt")
    if digest(weights) != cfg["weights_sha256"]:
        raise ValueError("Detector checksum mismatch")

    locked = json.loads(Path("results/fast_reid/locked.json").read_text())
    detector = YOLO(str(weights))
    encoder = FastEncoder("cuda:0", precision="fp16", use_cuda_graph=True)
    pred_opts = {k: cfg[k] for k in ("conf", "iou", "classes", "max_det")}
    thresh = cfg["tracker"]["track_high_thresh"]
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

        state = {"image": None, "boxes": None, "osnet_ms": 0.0, "extracted": 0, "skipped": 0}
        if args.variant == "P3_fp16graph":
            tracker = tracker_for("P3")
        else:
            def extract_fn(indices):
                t0 = perf_counter()
                out = encoder(state["image"], state["boxes"], thresh, indices=indices)
                if indices:
                    sync()
                state["osnet_ms"] += 1000 * (perf_counter() - t0)
                return out

            tracker = fast_tracker_for(
                clear_iou=locked["clear_iou"],
                refresh_stride=locked["refresh_stride"],
                conditional=True,
                extract_fn=extract_fn,
            )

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

            if args.variant == "P3_fp16graph":
                tracker.features = encoder(image, boxes, thresh)
                sync()
                encoded = perf_counter()
                osnet_ms = 1000 * (encoded - detected)
                tracks = tracker.update(boxes, image)
                done = perf_counter()
                tracking_ms = 1000 * (done - encoded)
                extracted = int((boxes.conf >= thresh).sum())
                skipped = 0
            else:
                state["image"] = image
                state["boxes"] = boxes
                state["osnet_ms"] = 0.0
                prev_ex = tracker.reid_stats["extracted"]
                prev_sk = tracker.reid_stats["skipped"]
                tracks = tracker.update(boxes, image)
                done = perf_counter()
                osnet_ms = state["osnet_ms"]
                tracking_ms = 1000 * (done - detected) - osnet_ms
                extracted = tracker.reid_stats["extracted"] - prev_ex
                skipped = tracker.reid_stats["skipped"] - prev_sk

            if i >= warmup:
                rows.append(dict(
                    mode=args.mode, method=args.variant, repeat=args.repeat, sequence=name, frame=frame,
                    decode_ms=1000 * (decoded - start),
                    yolo_ms=1000 * (detected - decoded),
                    nms_ms=nms_ms,
                    osnet_ms=osnet_ms,
                    tracking_ms=tracking_ms,
                    total_ms=1000 * (done - start),
                    detections=len(boxes), tracks=len(tracks),
                    extracted_crops=extracted, skipped_crops=skipped,
                    peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                    peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                ))
        print(args.mode, args.variant, args.repeat, name, flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dest = args.out_dir / f"{args.mode}_{args.variant}_{args.repeat}.csv"
    with dest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
