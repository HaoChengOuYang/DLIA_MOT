"""Aggregate the 15 independent runs and compare timing with locked MOT17 scores."""
import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

ROOT = Path("results/performance")
METHODS = ("B0", "B1", "P1", "P2", "P3")


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    accuracy = {row["method"]: row for row in read(Path("results/association/test.csv"))}
    output = []
    reference = None
    for method in METHODS:
        repeats = [read(ROOT / f"{method}_{i}.csv") for i in (1, 2, 3)]
        rows = sum(repeats, [])
        keys = [(r["repeat"], r["sequence"], r["frame"], r["detections"]) for r in rows]
        if reference is None:
            reference = keys
        if keys != reference or any(len(run) != 240 for run in repeats) or len(set(keys)) != 720:
            raise ValueError(f"Unpaired benchmark inputs for {method}")
        latency = [float(r["total_ms"]) for r in rows]
        fps = [1000 / np.mean([float(r["total_ms"]) for r in run]) for run in repeats]
        result = dict(method=method, frames=len(rows), fps=round(1000/np.mean(latency), 3),
                      fps_min=round(min(fps),3), fps_max=round(max(fps),3),
                      p95_ms=round(np.percentile(latency,95),3))
        for k in ("decode_ms","yolo_ms","osnet_ms","tracking_ms","total_ms"):
            result[k] = round(np.mean([float(r[k]) for r in rows]),3)
        for k in ("peak_allocated_mib", "peak_reserved_mib"):
            result[k] = round(max(float(r[k]) for r in rows),2)
        result.update({k: accuracy[method][k] for k in ("HOTA", "IDF1", "IDSW")})
        output.append(result)
    with (ROOT/"summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=output[0])
        writer.writeheader()
        writer.writerows(output)
    fig = Figure(figsize=(8, 4.5), layout="constrained")
    ax = fig.subplots()
    for row in output:
        fps, hota = row["fps"], float(row["HOTA"])
        ax.errorbar(fps, hota, xerr=[[fps-row["fps_min"]], [row["fps_max"]-fps]],
                    fmt="o", color="#087f77", capsize=4)
        ax.annotate(row["method"], (fps,hota), xytext=(5,7), textcoords="offset points")
    ax.margins(x=.13,y=.18)
    ax.grid(alpha=.2)
    ax.set(xlabel="Disk-to-tracks FPS (range across three runs)", ylabel="MOT17 HOTA",
           title="Tracking accuracy and inference speed")
    fig.savefig(ROOT/"accuracy_speed.png",dpi=160)


if __name__ == "__main__":
    main()
