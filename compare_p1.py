"""Export per-sequence comparisons and a synchronized three-method video."""
import csv
import shutil
import subprocess
from decimal import Decimal
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

OUT = Path("results/p1")
METHODS = ["B0", "B1", "P1"]
KEYS = ["HOTA", "IDF1", "MOTA", "IDSW", "CLR_TP", "CLR_FP", "CLR_FN", "Frag"]


def panel(tables):
    canvas = np.full((540, 960, 3), (38, 29, 21), np.uint8)
    white, mint, gray = (247, 247, 245), (181, 231, 91), (199, 186, 165)

    def label(x, y, text, size=.78, color=white):
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 2, cv2.LINE_AA)

    label(46, 55, "MOT17    /    7 sequences    /    2,659 frames", .76, mint)
    label(46, 113, "Tracking results", 1.25)
    for x, key in zip([46, 390, 530, 670, 810], ["Method", *KEYS[:4]]):
        label(x, 175, key, .7, gray)
    for i, (method, name) in enumerate(zip(METHODS, ["ByteTrack", "+ OSNet", "+ adaptive motion"])):
        row = tables[method]["COMBINED_SEQ"]
        y = 227 + 55*i
        label(46, y, method + "   " + name, .75, mint if i == 2 else white)
        for x, key in zip([390, 530, 670, 810], KEYS[:4]):
            label(x, y, row[key] if key == "IDSW" else f"{float(row[key]):.2f}")
    cv2.line(canvas, (46, 375), (912, 375), gray, 1)
    label(46, 421, "P1 estimated motion", .78, mint)
    label(46, 466, "move  /  accel  /  decel  /  stop  /  turn", .75)
    label(46, 506, "IDs reset for each sequence and method.", .64, gray)
    cv2.imwrite(str(OUT / "panel.png"), canvas)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    root = Path("runs/p1/test/all")
    for filename in ["metrics.csv", "config.json", "lengths.json", "P1_MOT17.mp4"]:
        shutil.copyfile(root / filename, OUT / filename)
    shutil.copytree(root / "evaluation/P1", OUT / "trackeval", dirs_exist_ok=True)
    shutil.copytree(root / "trackers/P1/data", OUT / "tracks", dirs_exist_ok=True)
    tables = {}
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y"]
    for method in METHODS:
        source = Path("runs") / method.lower() / "test/all"
        with (source / "metrics.csv").open() as stream:
            tables[method] = {r["sequence"]: r for r in csv.DictReader(stream)}
        cmd += ["-threads", "2", "-i", str(source / f"{method}_MOT17.mp4")]
    with (OUT / "comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sequence", "frames", "metric", *METHODS, "P1_minus_B1", "P1_minus_B0"])
        for name, row in tables["P1"].items():
            for key in KEYS:
                a, b, p = [Decimal(tables[m][name][key]) for m in METHODS]
                writer.writerow([name, row["frames"], key, a, b, p, p-b, p-a])
    panel(tables)
    filters = "".join(f"[{i}:v]scale=960:540,setsar=1[v{i}];" for i in range(3))
    filters += ("[v0][v1]hstack[top];[v2][3:v]hstack=shortest=1[bottom];"
                "[top][bottom]vstack=shortest=1[out]")
    subprocess.run(cmd + ["-loop", "1", "-framerate", "30", "-i", str(OUT / "panel.png"),
                          "-filter_complex", filters, "-map", "[out]", "-c:v", "libx264",
                          "-threads", "6", "-pix_fmt", "yuv420p", "-crf", "24",
                          "-preset", "veryfast", "-movflags", "+faststart",
                          str(OUT / "B0_B1_P1.mp4")], check=True)


if __name__ == "__main__":
    main()
