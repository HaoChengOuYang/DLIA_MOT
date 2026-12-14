"""B0: cache person detections, update ByteTrack every frame, export MOT and H.264."""
import argparse
import configparser
import hashlib
import json
import os
import subprocess
from collections import defaultdict, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / "settings"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
import cv2
import imageio_ffmpeg
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import YAML, IterableSimpleNamespace
from ultralytics.utils.checks import check_yaml

from eval_b0 import evaluate
from prepare_mot17 import SEQUENCES, download_and_extract_mot17


def bounds(n, split):
    half = int(n * 0.5)
    return (int(n * 0.4) + 1, half) if split == "tune" else (half + 1, n)


def prepare_gt(source, target, start, end):
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open() as src, target.open("w") as dst:
        for line in src:
            frame, rest = line.split(",", 1)
            if start <= int(frame) <= end:
                dst.write(f"{int(frame)-start+1},{rest}")


def draw(image, tracks, trails, title, states=None):
    for track in tracks:
        x1, y1, x2, y2, tid = map(int, track[:5])
        color = tuple(65 + (tid * k) % 190 for k in (47, 83, 129))
        trail = trails[tid]
        trail.append(((x1 + x2) // 2, y2))
        cv2.polylines(image, [np.int32(trail)], False, color, 2, cv2.LINE_AA)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        y = max(18, y1)
        label = f"ID {tid}"
        if states and tid in states:
            label += " " + states[tid]
        width = cv2.getTextSize(label, 0, .5, 1)[0][0]
        cv2.rectangle(image, (x1, y-18), (x1+width+6, y), color, -1)
        cv2.putText(image, label, (x1+3, y-4), 0, .5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.rectangle(image, (0, 0), (cv2.getTextSize(title, 0, .57, 1)[0][0]+20, 30), (26, 24, 19), -1)
    cv2.putText(image, title, (9, 21), 0, .57, (255, 255, 255), 1, cv2.LINE_AA)


def run_sequence(folder, out, model, config, args, replay=None):
    name = folder.name
    info = configparser.ConfigParser()
    info.read(folder / "seqinfo.ini")
    seq = info["Sequence"]
    n, w, h, fps = [seq.getint(k) for k in ("seqLength", "imWidth", "imHeight", "frameRate")]
    start, end = bounds(n, args.split)
    print(name, start, end, fps, flush=True)
    prepare_gt(folder / "gt/gt.txt", out / "gt" / name / "gt/gt.txt", start, end)
    method = getattr(replay, "method", "B1") if replay else "B0"
    tracker = replay.tracker if replay else BYTETracker(args=IterableSimpleNamespace(**config))
    trails = defaultdict(lambda: deque(maxlen=24))
    video = out / "videos" / (name + ".mp4")
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo",
           "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
           "-c:v", "libx264", "-threads", "4", "-preset", "veryfast", "-crf", "20",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder, (
        out / "trackers" / method / "data" / (name + ".txt")
    ).open("w") as mot, (out / "detections" / (name + ".jsonl")).open("r" if replay else "w") as cache:
        for local, frame in enumerate(range(start, end+1), 1):
            path = folder / "img1" / f"{frame:06d}.jpg"
            image = cv2.imread(str(path))
            if image is None or image.shape[:2] != (h, w):
                raise ValueError(path)
            if replay:
                boxes = replay.read(cache, frame, image)
            else:
                pred = model.predict(image, imgsz=640, conf=0.1, iou=0.7, classes=[0],
                                     device=args.device, verbose=False, max_det=300)[0]
                boxes = pred.boxes.cpu().numpy()
                cache.write(json.dumps({"frame": frame, "xyxy_conf_cls": boxes.data.tolist()}) + "\n")
            tracks = tracker.update(boxes, image)
            for track in tracks:
                x, y, right, bottom, tid, score = track[:6]
                mot.write(f"{local},{int(tid)},{x:.4f},{y:.4f},{right-x:.4f},{bottom-y:.4f},{score:.6f},-1,-1,-1\n")
            draw(image, tracks, trails, f"{method}  |  {name}  |  Frame {frame}  |  Tracks {len(tracks)}",
                 getattr(tracker, "states", None))
            encoder.stdin.write(image.tobytes())
            if local % 100 == 0:
                print(local, flush=True)
        if replay and cache.readline():
            raise ValueError("Extra cached frames")
    if encoder.returncode:
        raise RuntimeError(video)
    return end-start+1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["tune", "test"], default="tune")
    parser.add_argument("--sequence", choices=SEQUENCES)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    sequences = [args.sequence] if args.sequence else SEQUENCES
    out = ROOT / "runs/b0" / args.split / (args.sequence or "all")
    for path in ("trackers/B0/data", "videos", "detections"):
        (out / path).mkdir(parents=True, exist_ok=True)
    weights = ROOT / "runs/detect/mot17_yolo11s/weights/best.pt"
    config = YAML.load(check_yaml("bytetrack.yaml"))
    model = YOLO(str(weights))
    print(model.names, torch.__version__, flush=True)
    metadata = dict(vars(args), tracker=config, torch=torch.__version__, ultralytics=ultralytics.__version__,
                    weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                    imgsz=640, conf=0.1, iou=0.7, classes=[0], max_det=300)
    (out / "config.json").write_text(json.dumps(metadata, indent=2))
    train = download_and_extract_mot17(ROOT / "data/raw")
    lengths = {name: run_sequence(train / name, out, model, config, args) for name in sequences}
    (out / "lengths.json").write_text(json.dumps(lengths, indent=2))
    evaluate(out, lengths)


if __name__ == "__main__":
    main()
