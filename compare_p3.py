"""Paired five-way evaluation and a descriptive 2x2 interaction on B1/P1/P2/P3."""
import csv
import json
import shutil
import subprocess
from decimal import Decimal
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

import eval_recovery
from compare_p2 import KEYS
from motion import Motion

OUT = Path("results/p3")
METHODS = ["B0", "B1", "P1", "P2", "P3"]
ROOT = Path("runs/p3/test/all")


def contrasts(values):
    a, b, p, q, r = values
    return [r-a, r-b, r-p, r-q, (r-q)-(p-b)]


def tables():
    cfg = json.loads((ROOT / "config.json").read_text())
    lengths = json.loads((ROOT / "lengths.json").read_text())
    scores = {}
    for method in METHODS:
        src = Path("runs") / method.lower() / "test/all"
        other = json.loads((src / "config.json").read_text())
        keys = ["tracker", "weights_sha256"]
        if method != "B0":
            keys.extend(["alpha", "weight", "osnet_sha256", "min_iou", "detections_sha256"])
        if method.startswith("P"):
            keys.append("embeddings_sha256")
        if method == "P1":
            keys.append("motion_source_sha256")
        if method == "P2":
            keys.append("protection")
        for key in keys:
            if cfg[key] != other[key]:
                raise ValueError((method, key))
        if json.loads((src / "lengths.json").read_text()) != lengths:
            raise ValueError(method)
        for name in lengths:
            for rel in [f"detections/{name}.jsonl", f"gt/{name}/gt/gt.txt"]:
                if (src / rel).read_bytes() != (ROOT / rel).read_bytes():
                    raise ValueError((method, rel))
        with (src / "metrics.csv").open() as f:
            scores[method] = {r["sequence"]: r for r in csv.DictReader(f)}
    with (OUT / "comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sequence", "frames", "metric", *METHODS,
                         *["P3_minus_"+m for m in METHODS[:-1]], "interaction"])
        for name, row in scores["P3"].items():
            for key in KEYS:
                values = [Decimal(scores[m][name][key]) for m in METHODS]
                writer.writerow([name, row["frames"], key, *values, *contrasts(values)])
    return scores


def joint_events():
    eval_recovery.main(METHODS, OUT)
    with (OUT / "visibility_events.csv").open() as f:
        rows = list(csv.DictReader(f))
    with Path("results/p2/visibility_events.csv").open() as f:
        previous = list(csv.DictReader(f))
    if [{k:v for k,v in row.items() if k != "P3"} for row in rows] != previous:
        raise ValueError("Previous visibility events changed")
    states = {}
    for name in sorted({row["sequence"] for row in rows}):
        hist = {}
        gt = np.loadtxt(ROOT / f"gt/{name}/gt/gt.txt", delimiter=",")
        for t, tid, x, y, w, h, valid, cls, _ in sorted(gt, key=lambda r: r[0]):
            if valid != 1 or cls != 1:
                continue
            if tid not in hist:
                hist[tid] = Motion()
            m = hist[tid]
            states[name, tid, t] = m.state if m.frame == t-1 else "warmup"
            m.observe(t, (x+w/2, y+h/2), h)
    groups = {"all": [], "turn": [], "stop": [], "turn_or_stop": []}
    for row in rows:
        tags = {states[row["sequence"], int(row["gt_id"]), t]
                for t in range(int(row["before_local"])+1, int(row["after_local"]))}
        groups["all"].append(row)
        for state in ("turn", "stop"):
            if state in tags:
                groups[state].append(row)
        if tags & {"turn", "stop"}:
            groups["turn_or_stop"].append(row)
    with (OUT / "joint_events.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "events", *[m+"_same_id" for m in METHODS], "interaction_count"])
        for name, subset in groups.items():
            values = [sum(row[m]=="same" for row in subset) for m in METHODS]
            writer.writerow([name, len(subset), *values, contrasts(values)[-1]])


def video(scores):
    canvas = np.full((360, 640, 3), (38, 29, 21), np.uint8)
    def label(x, y, text, size=.65, accent=False):
        color = (181, 231, 91) if accent else (247, 247, 245)
        cv2.putText(canvas, text, (x, y), 0, size, color, 2, cv2.LINE_AA)

    label(23, 38, "MOT17   /   2,659 frames", .82, True)
    columns = [24, 236, 337, 436, 540]
    for x, key in zip(columns, ["Method", *KEYS[:4]]):
        label(x, 85, key)
    for i, (m, desc) in enumerate(zip(METHODS, ["ByteTrack", "OSNet", "Motion", "Protection", "Combined"])):
        row = scores[m]["COMBINED_SEQ"]
        values = [m+"  "+desc, *[f"{float(row[k]):.2f}" for k in KEYS[:3]], row["IDSW"]]
        for x, text in zip(columns, values):
            label(x, 126+i*41, text, .65, m=="P3")
    label(24, 334, "IDs reset by method and sequence", .55)
    cv2.imwrite(str(OUT / "panel.png"), canvas)
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y"]
    for m in METHODS:
        cmd += ["-threads", "2", "-i", f"runs/{m.lower()}/test/all/{m}_MOT17.mp4"]
    filters = "".join(f"[{i}:v]scale=640:360,setsar=1[v{i}];" for i in range(5))
    filters += ("[v0][v1][v2]hstack=inputs=3[top];[v3][v4][5:v]hstack=inputs=3:shortest=1[bottom];"
                "[top][bottom]vstack=shortest=1[out]")
    subprocess.run(cmd + ["-loop", "1", "-framerate", "30", "-i", str(OUT / "panel.png"),
                          "-filter_complex", filters, "-map", "[out]", "-c:v", "libx264",
                          "-threads", "6", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "veryfast",
                          "-movflags", "+faststart", str(OUT / "B0_B1_P1_P2_P3.mp4")], check=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for filename in ["metrics.csv", "config.json", "lengths.json", "P3_MOT17.mp4"]:
        shutil.copyfile(ROOT / filename, OUT / filename)
    shutil.copytree(ROOT / "evaluation/P3", OUT / "trackeval", dirs_exist_ok=True)
    shutil.copytree(ROOT / "trackers/P3/data", OUT / "tracks", dirs_exist_ok=True)
    scores = tables()
    joint_events()
    video(scores)
