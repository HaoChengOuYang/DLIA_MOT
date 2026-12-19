"""Offline linear interpolation of short gaps inside each output track (MOT txt format)."""
from pathlib import Path

import numpy as np


def interpolate_rows(rows, max_gap):
    rows = np.asarray(rows, float).reshape(-1, 10)
    out = [rows]
    for tid in np.unique(rows[:, 1]):
        track = rows[rows[:, 1] == tid]
        track = track[np.argsort(track[:, 0])]
        for a, b in zip(track[:-1], track[1:]):
            missing = int(b[0] - a[0]) - 1
            if not 0 < missing <= max_gap:
                continue
            w = (np.arange(1, missing + 1) / (missing + 1))[:, None]
            fill = np.repeat(a[None], missing, 0)
            fill[:, 0] = a[0] + np.arange(1, missing + 1)
            fill[:, 2:6] = (1 - w) * a[2:6] + w * b[2:6]
            fill[:, 6] = min(a[6], b[6])
            out.append(fill)
    rows = np.concatenate(out)
    return rows[np.lexsort((rows[:, 1], rows[:, 0]))]


def interpolate_dir(src, dst, max_gap):
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for path in sorted(Path(src).glob("*.txt")):
        rows = np.loadtxt(path, delimiter=",", ndmin=2) if path.stat().st_size else np.zeros((0, 10))
        with (dst / path.name).open("w") as f:
            for r in interpolate_rows(rows, max_gap):
                f.write(f"{int(r[0])},{int(r[1])},{r[2]:.4f},{r[3]:.4f},{r[4]:.4f},{r[5]:.4f},{r[6]:.6f},-1,-1,-1\n")
