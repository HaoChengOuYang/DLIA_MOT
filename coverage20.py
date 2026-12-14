"""Count available candidates and derive an optimistic per-frame coverage bound."""
import csv
from pathlib import Path
import numpy as np


def main():
    root = Path("results/mot20")
    with (root/"B0/metrics.csv").open() as stream:
        seqs = list(csv.DictReader(stream))[:-1]
    counts = []
    for seq in seqs:
        name = seq["sequence"]
        gt = np.loadtxt(Path("data/raw/MOT20/train")/name/"gt/gt.txt", delimiter=",")
        valid = gt[(gt[:,6]==1) & (gt[:,7]==1)]
        target = np.bincount(valid[:,0].astype(int), minlength=int(seq["frames"])+1)[1:]
        assert target.sum() == int(seq["CLR_TP"])+int(seq["CLR_FN"])
        sizes = []
        for path in sorted(Path("runs/mot20/cache").glob(name+"_*.npz")):
            with np.load(path) as z:
                sizes.extend(np.diff(z["offsets"]))
        sizes = np.array(sizes)
        assert sizes.shape == target.shape
        counts.append([name,len(sizes),target.sum(),sizes.sum(),np.minimum(sizes,target).sum(),
                       (sizes==300).sum()])
    counts.append(["combined", *np.sum([r[1:] for r in counts],axis=0)])
    with (root/"coverage.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sequence","frames","valid_gt","detections","capacity","frames_at_cap","upper_pct"])
        for row in counts:
            writer.writerow([*row,round(100*row[4]/row[2],4)])


if __name__ == "__main__":
    main()
