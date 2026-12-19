"""Stratify the locked MOT17 results without modifying or rerunning trackers."""
import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from eval_b0 import evaluate
from eval_recovery import match
from motion import Motion
from optimize import METHODS, write

ROOT = Path("results/association")
BASE = Path("runs/b0/test/all")
OUT = Path("results/robustness")
STATIC = {"02", "04", "09"}
MOVING = {"05", "10", "11", "13"}


def camera(name):
    code = name.split("-")[1]
    if code in STATIC:
        return "static"
    if code in MOVING:
        return "moving"
    raise ValueError(name)


def person_gt(name):
    rows = np.loadtxt(BASE / f"gt/{name}/gt/gt.txt", delimiter=",", ndmin=2)
    by_frame = defaultdict(list)
    for row in rows:
        if row[6] == row[7] == 1:
            by_frame[int(row[0])].append(row)
    return by_frame


def tracks_for(method, name):
    return np.loadtxt(ROOT / method / "tracks" / f"{name}.txt", delimiter=",", ndmin=2)


def ground_truth_groups(by_frame):
    history = defaultdict(Motion)
    groups = {}
    for frame, entries in sorted(by_frame.items()):
        density = "under_15" if len(entries) < 15 else "15_to_29" if len(entries) < 30 else "30_plus"
        for row in entries:
            tid = int(row[1])
            x, y, w, h, vis = *row[2:6], row[8]
            tracker = history[tid]
            state = tracker.state if tracker.frame == frame-1 else "warmup"
            tracker.observe(frame, (x+w/2, y+h/2), h)
            visibility = "unknown" if not 0 <= vis <= 1 else (
                "low" if vis < .3 else "middle" if vis < .7 else "high")
            groups[(frame,tid)] = (("density",density), ("visibility",visibility), ("motion",state))
    return groups


def report_conditions(lengths):
    counts = defaultdict(Counter)
    seqs = []
    groups_by_sequence = {}
    for name,n in lengths.items():
        by_frame = person_gt(name)
        groups = ground_truth_groups(by_frame)
        groups_by_sequence[name] = groups
        seqs.append(dict(sequence=name, camera=camera(name), frames=n, gt_boxes=len(groups),
                         mean_gt_per_frame=round(len(groups)/n,3)))
        for method in METHODS:
            matched = match(by_frame, tracks_for(method,name))
            for (frame,tid), strata in groups.items():
                now = matched.get((frame,tid))
                prev = matched.get((frame-1,tid))
                for variable, value in strata:
                    c = counts[(method,variable,value)]
                    c["gt"] += 1
                    c["matched"] += now is not None
                    if now is not None and prev is not None:
                        c["adjacent_pairs"] += 1
                        c["changes"] += now != prev
    if sum(seq["gt_boxes"] for seq in seqs) != 54042:
        raise ValueError("Analysis GT differs from locked MOT17 split")
    write(OUT/"sequence_context.csv", seqs)
    rows = []
    for (method,variable,value), c in sorted(counts.items()):
        rows.append(dict(method=method, variable=variable, group=value, gt=c["gt"],
                         matched=c["matched"], match_pct=round(100*c["matched"]/c["gt"],4),
                         adjacent_pairs=c["adjacent_pairs"], changes=c["changes"],
                         changes_per_1000=round(1000*c["changes"]/c["adjacent_pairs"],4)
                         if c["adjacent_pairs"] else ""))
    write(OUT/"condition_diagnostics.csv", rows)
    return groups_by_sequence


def report_events(groups_by_sequence):
    with (ROOT/"visibility_events.csv").open(newline="") as stream:
        events = list(csv.DictReader(stream))
    if len(events) != 96:
        raise ValueError("Unexpected visibility-event cohort")
    counts = defaultdict(Counter)
    for event in events:
        frames = range(int(event["before_local"])+1,int(event["after_local"]))
        groups = groups_by_sequence[event["sequence"]]
        tid = int(event["gt_id"])
        states = {dict(groups[frame,tid])["motion"] for frame in frames}
        cohorts = ["all",camera(event["sequence"])]
        cohorts.extend(state for state in ("accel","decel","turn","stop") if state in states)
        if states & {"turn","stop"}:
            cohorts.append("turn_or_stop")
        for cohort in cohorts:
            for method in METHODS:
                counts[cohort,method][event[method]] += 1
    rows = []
    keys = ["same","different","missing_before","missing_after"]
    for (cohort,method), c in sorted(counts.items()):
        trials = sum(c.values())
        rows.append(dict(group=cohort,method=method,events=trials,
                         **{key:c[key] for key in keys},same_pct=round(100*c["same"]/trials,4)))
    write(OUT/"visibility_motion_events.csv", rows)


def report_cameras(lengths):
    rows = []
    for kind in ("static","moving"):
        subset = {name:n for name,n in lengths.items() if camera(name) == kind}
        run = Path("runs/robustness") / kind
        for name in subset:
            gt = Path(f"gt/{name}/gt/gt.txt")
            (run/gt).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(BASE/gt,run/gt)
        for method in METHODS:
            folder = run/"trackers"/method/"data"
            folder.mkdir(parents=True,exist_ok=True)
            for name in subset:
                shutil.copyfile(ROOT/method/"tracks"/(name+".txt"),folder/(name+".txt"))
            results = evaluate(run,subset,method)
            rows.append(dict(camera=kind,method=method,**results[-1]))
    write(OUT/"camera_trackeval.csv",rows)


def plot_conditions():
    from matplotlib.figure import Figure

    with (OUT/"condition_diagnostics.csv").open(newline="") as stream:
        table = {(r["method"],r["variable"],r["group"]):r for r in csv.DictReader(stream)}
    fig = Figure(figsize=(10,4.8),layout="constrained")
    panels = [
        ("visibility", ("low","middle","high"), ("<0.30","0.30–0.69","≥0.70"),
         "match_pct", "GT boxes matched (%)", "Visibility"),
        ("density", ("under_15","15_to_29","30_plus"), ("<15","15–29","≥30"),
         "changes_per_1000", "ID changes per 1,000 matched pairs", "Pedestrians per frame"),
    ]
    for ax,(variable,groups,labels,metric,ylabel,xlabel) in zip(fig.subplots(1,2),panels,strict=True):
        for i,(method,color) in enumerate(zip(METHODS,("#50616f","#74659b","#bd6b40","#627c38","#00776f"),strict=True)):
            values = [float(table[method,variable,group][metric]) for group in groups]
            ax.bar(np.arange(len(groups))+(i-2)*.15,values,width=.14,label=method,color=color)
        ax.set(xticks=range(len(groups)),xticklabels=labels,xlabel=xlabel,ylabel=ylabel)
        ax.grid(axis="y",alpha=.2)
    fig.legend(*fig.axes[0].get_legend_handles_labels(),loc="outside upper center",ncol=5,frameon=False)
    fig.savefig(OUT/"condition_diagnostics.png",dpi=150)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lengths = json.loads((BASE/"lengths.json").read_text())
    report_events(report_conditions(lengths))
    report_cameras(lengths)
    plot_conditions()


if __name__ == "__main__":
    main()
