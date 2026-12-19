"""Plot paired tracking changes for the C1 detector ablation."""
import csv
from pathlib import Path

from matplotlib.figure import Figure


def main():
    root = Path("results/c1_tracking")
    with (root / "comparison.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    fig = Figure(figsize=(10, 5.6), layout="constrained")
    for ax, metric in zip(fig.subplots(1, 3), ("HOTA", "IDF1", "MOTA"), strict=True):
        selected = [r for r in rows if r["metric"] == metric]
        labels = ["Overall" if r["sequence"] == "COMBINED_SEQ" else r["sequence"].split("-")[1]
                  for r in selected]
        changes = [float(r["delta"]) for r in selected]
        ax.barh(labels, changes, color=["#08786e" if v >= 0 else "#b44b38" for v in changes])
        ax.invert_yaxis()
        ax.axvline(0, color="#6b7580", linewidth=.9)
        ax.grid(axis="x", alpha=.2)
        ax.set(title=metric, xlabel="Change in points")
    fig.suptitle("C1   /   MOT17-fine-tuned YOLO11s versus COCO with ByteTrack")
    fig.savefig(root / "comparison.png", dpi=150)


if __name__ == "__main__":
    main()
