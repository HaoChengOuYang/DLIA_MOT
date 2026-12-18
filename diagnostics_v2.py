"""Diagnostics for v2 final runs: re-find precision, static vs moving cameras, visibility recovery."""
import csv
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from eval_b0 import evaluate
from eval_recovery import main as recovery_main, match
from robustness import MOVING, STATIC


def _gt(path):
    gt = defaultdict(list)
    for row in np.loadtxt(path, delimiter=",", ndmin=2):
        if row[6] == 1 and row[7] == 1:
            gt[int(row[0])].append(row)
    return gt


def refind_precision(run_dir, gt_root):
    """A re-find is correct when the GT ID under the track at the re-find frame equals the one at its last frame before loss."""
    run_dir, gt_root = Path(run_dir), Path(gt_root)
    with (run_dir / "refind.csv").open() as f:
        events = [(r["sequence"], int(r["frame"]), int(r["track_id"])) for r in csv.DictReader(f)]
    data = next((run_dir / "trackers").glob("*/data"))
    owners, frames = {}, {}
    for seq in sorted({e[0] for e in events}):
        tracks = np.loadtxt(data / f"{seq}.txt", delimiter=",", ndmin=2)
        owners[seq] = {(t, tid): g for (t, g), tid in match(_gt(gt_root / seq / "gt/gt.txt"), tracks).items()}
        frames[seq] = defaultdict(list)
        for t, tid in tracks[:, :2].astype(int):
            frames[seq][tid].append(t)
    correct = unmatched = 0
    for seq, f, tid in events:
        before = max((t for t in frames[seq][tid] if t < f), default=None)
        now, old = owners[seq].get((f, tid)), owners[seq].get((before, tid))
        if now is None or old is None:
            unmatched += 1
        elif now == old:
            correct += 1
    total = len(events)
    return dict(total=total, correct=correct, unmatched=unmatched, precision=correct / total if total else None)


def camera_groups(run_dir, lengths, row):
    run_dir = Path(run_dir)
    out = []
    for group, ids in (("static", STATIC), ("moving", MOVING)):
        names = [n for n in lengths if n.split("-")[1] in ids]
        if not names:
            continue
        root = run_dir / "groups" / group
        for name in names:
            target = root / "gt" / name / "gt"
            target.mkdir(parents=True, exist_ok=True)
            shutil.copy(run_dir / "gt" / name / "gt/gt.txt", target / "gt.txt")
            (root / "trackers" / row / "data").mkdir(parents=True, exist_ok=True)
            shutil.copy(run_dir / "trackers" / row / "data" / f"{name}.txt", root / "trackers" / row / "data" / f"{name}.txt")
        combined = evaluate(root, {n: lengths[n] for n in names}, row)[-1]
        out.append(dict(group=group, **{k: v for k, v in combined.items() if k != "sequence"}))
    return out


def visibility(tag_dir, rows):
    """Visibility-dip recovery (eval_recovery) over the rows' archived tracks; GT and lengths come from the first row."""
    tag_dir = Path(tag_dir)
    recovery_main(methods=rows, out=tag_dir / "recovery", track_root=tag_dir, root=tag_dir / rows[0])
