"""Check all output videos and the correspondence between GT, detections and results."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def verify(root):
    method = next(m for m in ("P3", "P2", "P1", "B1", "B0") if (root / "trackers" / m).exists())
    lengths = json.loads((root / "lengths.json").read_text())
    with (root / "metrics.csv").open() as stream:
        scores = {row["sequence"]: row for row in csv.DictReader(stream)}
    if int(scores["COMBINED_SEQ"]["frames"]) != sum(lengths.values()):
        raise ValueError("Frame count mismatch")
    for name, length in lengths.items():
        video = cv2.VideoCapture(str(root / "videos" / (name + ".mp4")))
        fps = video.get(cv2.CAP_PROP_FPS)
        count = 0
        while video.grab():
            count += 1
            if count == length // 2:
                ok, image = video.retrieve()
                if not ok or not cv2.imwrite(str(root / (name + ".jpg")), image):
                    raise ValueError(name)
        video.release()
        with (root / "detections" / (name + ".jsonl")).open() as cache:
            frames = [json.loads(line)["frame"] for line in cache]
        if count != length or frames != list(range(frames[0], frames[0]+length)):
            raise ValueError(f"{name} incomplete video or detections")
        rows = np.loadtxt(root / "trackers" / method / "data" / (name + ".txt"), delimiter=",", ndmin=2)
        if (rows.shape[1] != 10 or not np.isfinite(rows).all() or
                len(np.unique(rows[:, :2], axis=0)) != len(rows) or
                np.any(rows[:, 0] < 1) or np.any(rows[:, 0] > length) or np.any(rows[:, 4:6] <= 0)):
            raise ValueError(f"{name} invalid tracks")
        gt = np.loadtxt(root / "gt" / name / "gt/gt.txt", delimiter=",", ndmin=2)
        valid = np.sum((gt[:, 6] == 1) & (gt[:, 7] == 1))
        if valid != int(scores[name]["CLR_TP"]) + int(scores[name]["CLR_FN"]):
            raise ValueError(f"{name} GT mismatch")
        print(name, count, "frames", fps, "fps,", len(rows), "boxes,", valid, "GT", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    verify(parser.parse_args().root)
