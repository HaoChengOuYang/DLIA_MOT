"""Count line crossings on the MOT17 test split for GT and the five locked trackers.

Inputs (all existing, nothing is re-run):
  configs/count_lines.json                 lines fixed from train-split GT
  data/raw/MOT17/train/<seq>/gt/gt.txt      ground truth (test half re-indexed)
  results/association/<M>/tracks/<seq>.txt  optimized, locked tracker output

Outputs under results/counting/:
  events.csv       every crossing event (GT and methods) with match status
  counts.csv       IN / OUT counts and errors per method, sequence and line
  summary.csv      MAE, bias, relative error and event F1 per method and subset
  bootstrap.csv    paired bootstrap of the MAE difference versus B0 over lines
  sensitivity.csv  MAE under other anti-jitter settings (descriptive only)
  directions.csv   eight-way motion-direction distributions and TV distance
  causes.csv       likely cause of every unmatched (FP or FN) crossing event
"""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from counting import DIRECTIONS, Line, MotionAnalyzer, count_frames, load_mot, match_events

METHODS = ["B0", "B1", "P1", "P2", "P3"]
TRACKS = Path("results/association")
TRAIN = Path("data/raw/MOT17/train")
OUT = Path("results/counting")
CONFIG = Path("configs/count_lines.json")
FRAME_TOL_S = 0.5      # event matching tolerance in seconds
DIST_TOL_FRAC = 0.10   # event matching tolerance as a fraction of image height
LABELS = list(DIRECTIONS) + ["STOP"]


def test_gt(name, n):
    """GT for frames floor(N/2)+1..N re-indexed from 1, as in run_b0.prepare_gt."""
    half = int(n * 0.5)
    full = load_mot(TRAIN / name / "gt/gt.txt", gt=True)
    return {t - half: v for t, v in full.items() if t > half}


def load_sources(name, n):
    sources = {"GT": test_gt(name, n)}
    for m in METHODS:
        sources[m] = load_mot(TRACKS / m / "tracks" / f"{name}.txt")
    return sources


def rule_params(rule, info):
    return dict(margin=rule["margin_frac"] * info["imHeight"], confirm=rule["confirm"],
                extent_tol=rule.get("extent_tol", 0.0), once=rule.get("once", False),
                margin_rel=rule.get("margin_rel", 0.0))


def count_all(config, sources_by_seq, rule):
    """Return {(seq, line_key, source): counter}."""
    out = {}
    for name, seq in config["sequences"].items():
        length = seq["seqLength"] - int(seq["seqLength"] * 0.5)
        for key, spec in seq["lines"].items():
            line = Line(*spec["points"], name=spec["name"])
            for src, frames in sources_by_seq[name].items():
                out[name, key, src] = count_frames(frames, line, length, **rule_params(rule, seq))
    return out


def count_rows(config, counters):
    rows = []
    for name, seq in config["sequences"].items():
        for key, spec in seq["lines"].items():
            gt = counters[name, key, "GT"].counts
            for m in METHODS:
                p = counters[name, key, m].counts
                rows.append(dict(method=m, sequence=name, camera=seq["camera"], line=spec["name"],
                                 gt_in=gt["IN"], gt_out=gt["OUT"], pred_in=p["IN"], pred_out=p["OUT"],
                                 err_in=p["IN"] - gt["IN"], err_out=p["OUT"] - gt["OUT"],
                                 err_net=(p["IN"] - p["OUT"]) - (gt["IN"] - gt["OUT"])))
    return rows


def mae(rows):
    cells = [abs(r[k]) for r in rows for k in ("err_in", "err_out")]
    return float(np.mean(cells)) if cells else float("nan")


def summarize(rows, event_stats):
    out = []
    for subset in ("all", "static", "moving"):
        for m in METHODS:
            sel = [r for r in rows if r["method"] == m and (subset == "all" or r["camera"] == subset)]
            gt_total = sum(r["gt_in"] + r["gt_out"] for r in sel)
            abs_total = sum(abs(r["err_in"]) + abs(r["err_out"]) for r in sel)
            ev = [event_stats[r["sequence"], r["line"], m] for r in sel]
            tp, fp, fn = (sum(e[i] for e in ev) for i in range(3))
            prec = tp / (tp + fp) if tp + fp else float("nan")
            rec = tp / (tp + fn) if tp + fn else float("nan")
            out.append(dict(
                subset=subset, method=m, lines=len(sel), cells=2 * len(sel), gt_crossings=gt_total,
                pred_crossings=sum(r["pred_in"] + r["pred_out"] for r in sel),
                MAE=round(mae(sel), 4),
                MAE_in=round(float(np.mean([abs(r["err_in"]) for r in sel])), 4),
                MAE_out=round(float(np.mean([abs(r["err_out"]) for r in sel])), 4),
                net_MAE=round(float(np.mean([abs(r["err_net"]) for r in sel])), 4),
                bias=round(float(np.mean([r[k] for r in sel for k in ("err_in", "err_out")])), 4),
                total_abs_error=abs_total,
                relative_error_pct=round(100 * abs_total / gt_total, 2) if gt_total else float("nan"),
                event_TP=tp, event_FP=fp, event_FN=fn, event_precision=round(prec, 4),
                event_recall=round(rec, 4),
                event_F1=round(2 * prec * rec / (prec + rec), 4) if tp else 0.0))
    return out


def bootstrap(rows, reps=10000, seed=0):
    """Paired bootstrap over lines of MAE(method) - MAE(B0)."""
    rng = np.random.default_rng(seed)
    keys = sorted({(r["sequence"], r["line"]) for r in rows})
    per = {m: np.array([[abs(r["err_in"]) + abs(r["err_out"]) for r in rows
                         if r["method"] == m and (r["sequence"], r["line"]) == k][0] for k in keys]) / 2
           for m in METHODS}
    idx = rng.integers(0, len(keys), (reps, len(keys)))
    out = []
    for m in METHODS[1:]:
        diff = per[m] - per["B0"]
        boot = diff[idx].mean(1)
        out.append(dict(method=m, reference="B0", lines=len(keys), MAE_diff=round(float(diff.mean()), 4),
                        ci95_low=round(float(np.percentile(boot, 2.5)), 4),
                        ci95_high=round(float(np.percentile(boot, 97.5)), 4),
                        lines_better=int((diff < 0).sum()), lines_worse=int((diff > 0).sum()),
                        lines_tied=int((diff == 0).sum())))
    return out


def match_all(config, counters):
    stats, events = {}, []
    for name, seq in config["sequences"].items():
        frame_tol = round(FRAME_TOL_S * seq["frameRate"])
        dist_tol = DIST_TOL_FRAC * seq["imHeight"]
        half = int(seq["seqLength"] * 0.5)
        for key, spec in seq["lines"].items():
            truth = counters[name, key, "GT"].events
            gt_status = {}
            for m in METHODS:
                pred = counters[name, key, m].events
                pairs, fp, fn = match_events(pred, truth, frame_tol, dist_tol)
                stats[name, spec["name"], m] = (len(pairs), len(fp), len(fn))
                matched = dict(pairs)
                for i, e in enumerate(pred):
                    events.append(dict(source=m, sequence=name, line=spec["name"], frame=e.frame,
                                       source_frame=e.frame + half, track_id=e.track_id, direction=e.direction,
                                       x=round(e.x, 1), y=round(e.y, 1),
                                       status="TP" if i in matched else "FP",
                                       gt_track_id=truth[matched[i]].track_id if i in matched else ""))
                for j in fn:
                    gt_status.setdefault(j, []).append(m)
            for j, e in enumerate(truth):
                events.append(dict(source="GT", sequence=name, line=spec["name"], frame=e.frame,
                                   source_frame=e.frame + half, track_id=e.track_id, direction=e.direction,
                                   x=round(e.x, 1), y=round(e.y, 1),
                                   status="missed_by:" + "|".join(gt_status.get(j, [])) if j in gt_status else "found_by_all",
                                   gt_track_id=e.track_id))
    return stats, events


def iou(a, b):
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / (a[2] * a[3] + b[2] * b[3] - inter) if inter else 0.0


def best_match(box, candidates):
    scored = [(iou(box, b), k) for k, b in candidates.items()]
    return max(scored) if scored else (0.0, None)


def causes(config, sources_by_seq, events):
    """Attribute each unmatched event using IoU >= 0.5 box matches at the event frame.

    FP causes: no_gt_box (false or ignored-region track), gt_no_crossing (the
    matched person did not cross under the same rule, e.g. box jitter or
    truncated GT), double_count (the person's GT crossing was already matched
    to another predicted ID, typically after an ID switch), mismatch (GT
    crossing exists but outside the matching tolerance).
    FN causes: not_detected (no predicted box on the person), id_new_after_line
    (predicted ID first seen on the new side, so it never had an old side),
    id_switch_near_line (the ID covering the person changed within the
    tolerance window), other (tracked but suppressed by hysteresis,
    confirmation or extent).
    """
    rows, ign = [], {}
    for name, seq in config["sequences"].items():
        half = int(seq["seqLength"] * 0.5)
        allgt = load_mot(TRAIN / name / "gt/gt.txt")
        ign[name] = {t - half: {k: b for k, b in v.items() if k not in sources_by_seq[name]["GT"].get(t - half, {})}
                     for t, v in allgt.items() if t > half}
    by_key = defaultdict(list)
    for e in events:
        by_key[e["sequence"], e["line"], e["source"]].append(e)
    for e in events:
        name, frame, src = e["sequence"], e["frame"], e["source"]
        seq = config["sequences"][name]
        tol = round(FRAME_TOL_S * seq["frameRate"])
        gt = sources_by_seq[name]["GT"]
        if src != "GT" and e["status"] == "FP":
            box = sources_by_seq[name][src][frame][e["track_id"]]
            score, gid = best_match(box, gt.get(frame, {}))
            if score < 0.5:
                cause = "ignored_gt_box" if best_match(box, ign[name].get(frame, {}))[0] >= 0.5 else "no_gt_box"
            else:
                same = [g for g in by_key[name, e["line"], "GT"] if g["track_id"] == gid and g["direction"] == e["direction"]]
                if not same:
                    cause = "gt_no_crossing"
                elif any(abs(g["frame"] - frame) <= tol for g in same):
                    cause = "double_count"
                else:
                    cause = "mismatch"
            rows.append(dict(source=src, sequence=name, line=e["line"], kind="FP", frame=frame,
                             track_id=e["track_id"], direction=e["direction"], cause=cause))
        elif src == "GT" and e["status"].startswith("missed_by:"):
            for m in e["status"].split(":", 1)[1].split("|"):
                tracks = sources_by_seq[name][m]
                score, pid = best_match(gt[frame][e["track_id"]], tracks.get(frame, {}))
                if score < 0.5:
                    cause = "not_detected"
                else:
                    first = min(t for t, v in tracks.items() if pid in v)
                    earlier = [best_match(gt[t][e["track_id"]], tracks.get(t, {}))[1]
                               for t in range(max(1, frame - tol), frame) if e["track_id"] in gt.get(t, {})]
                    if first >= frame - 1:
                        cause = "id_new_after_line"
                    elif any(p is not None and p != pid for p in earlier):
                        cause = "id_switch_near_line"
                    else:
                        cause = "other"
                rows.append(dict(source=m, sequence=name, line=e["line"], kind="FN", frame=frame,
                                 track_id=e["track_id"], direction=e["direction"], cause=cause))
    return rows


def directions(config, sources_by_seq):
    rows = []
    for name, seq in config["sequences"].items():
        hist = {}
        for src, frames in sources_by_seq[name].items():
            m = MotionAnalyzer(seq["frameRate"])
            c = Counter()
            for t in sorted(frames):
                for v in m.update(t, frames[t]).values():
                    if v:
                        c[v[2]] += 1
            hist[src] = c
        gt_total = sum(hist["GT"].values())
        for src, c in hist.items():
            total = sum(c.values())
            p = {k: c[k] / total for k in LABELS}
            q = {k: hist["GT"][k] / gt_total for k in LABELS}
            moving = {k: v for k, v in c.items() if k != "STOP"}
            rows.append(dict(source=src, sequence=name, camera=seq["camera"], track_frames=total,
                             dominant=max(moving, key=moving.get) if moving else "STOP",
                             TV_to_GT=round(0.5 * sum(abs(p[k] - q[k]) for k in LABELS), 4),
                             **{f"pct_{k}": round(100 * p[k], 2) for k in LABELS}))
    return rows


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    config = json.loads(CONFIG.read_text())
    sources = {name: load_sources(name, seq["seqLength"]) for name, seq in config["sequences"].items()}
    counters = count_all(config, sources, config["rule"])
    rows = count_rows(config, counters)
    stats, events = match_all(config, counters)
    summary = summarize(rows, stats)
    write(OUT / "counts.csv", rows)
    write(OUT / "events.csv", events)
    write(OUT / "summary.csv", summary)
    write(OUT / "bootstrap.csv", bootstrap(rows))
    sens = []
    variants = [dict(margin_frac=m, confirm=c) for m in (0.0, 0.005, 0.01, 0.02) for c in (1, 2, 3)]
    variants += [dict(margin_rel=r) for r in (0.1, 0.2, 0.3)] + [dict(once=True), dict(margin_rel=0.2, once=True)]
    for change in variants:
        rule = dict(config["rule"], **change)
        r = count_rows(config, count_all(config, sources, rule))
        gt = sum(x["gt_in"] + x["gt_out"] for x in r if x["method"] == "B0")
        sens.append(dict(margin_frac=rule["margin_frac"], confirm=rule["confirm"],
                         margin_rel=rule.get("margin_rel", 0.0), once=rule.get("once", False),
                         gt_crossings=gt, locked=rule == config["rule"],
                         **{f"MAE_{m}": round(mae([x for x in r if x["method"] == m]), 4) for m in METHODS},
                         **{f"relerr_{m}": round(100 * sum(abs(x["err_in"]) + abs(x["err_out"]) for x in r
                                                         if x["method"] == m) / gt, 2) for m in METHODS}))
    write(OUT / "sensitivity.csv", sens)
    write(OUT / "directions.csv", directions(config, sources))
    write(OUT / "causes.csv", causes(config, sources, events))
    for s in summary:
        if s["subset"] == "all":
            print(s["method"], s["gt_crossings"], s["pred_crossings"], s["MAE"], s["bias"], s["event_F1"])


if __name__ == "__main__":
    main()
