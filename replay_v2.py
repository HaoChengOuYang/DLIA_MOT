"""Replay v2 tracker rows over a v2 cache and score them with TrackEval.

  python replay_v2.py parity   # v2 core reproduces the locked association study byte for byte
  python replay_v2.py f2|rho|gap --cache runs/v2/cache/old640/tune   # tune-only selection, in this order
"""
import argparse
import csv
import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
from ultralytics.engine.results import Boxes

from cache_v2 import MOT17, MOT20, load_split
from eval_b0 import evaluate
from run_b0 import prepare_gt
from interpolate import interpolate_dir
from tracker_v2 import DISPLAY, VARIANTS, TrackerConfig, config_for, make_tracker

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "runs/v2/cache"
RESULTS = ROOT / "results/v2"


def mot_line(frame, x, y, r, b, tid, score):
    return f"{frame},{int(tid)},{x:.4f},{y:.4f},{r-x:.4f},{b-y:.4f},{score:.6f},-1,-1,-1\n"


def run(cache_dir, row, cfg, out, split, cmc_dir=None, force_fps=None):
    """Write out/trackers/{row}/data/{seq}.txt, out/gt and out/refind.csv; return TrackEval's combined row."""
    data = load_split(cache_dir)
    out = Path(out)
    tracks = out / "trackers" / row / "data"
    tracks.mkdir(parents=True, exist_ok=True)
    benchmark = "MOT20" if next(iter(data)).startswith("MOT20") else "MOT17"
    refinds = []
    for name, seq in data.items():
        source = (MOT20 if benchmark == "MOT20" else MOT17) / name / "gt/gt.txt"
        prepare_gt(source, out / "gt" / name / "gt/gt.txt", seq.first, seq.first + len(seq.boxes) - 1)
        tracker = make_tracker(replace(cfg, fps=force_fps or seq.fps))
        warps = None
        if cfg.cmc:
            with np.load(Path(cmc_dir or CACHE.parent / "cmc" / benchmark / split) / f"{name}.npz") as z:
                warps = z["H"]
            if len(warps) != len(seq.boxes):
                raise ValueError(f"CMC length mismatch: {name}")
        with (tracks / f"{name}.txt").open("w") as stream:
            for t, (boxes, feats) in enumerate(zip(seq.boxes, seq.feats), 1):
                tracker.features = feats
                if warps is not None:
                    tracker.warp = warps[t - 1]
                for x, y, r, b, tid, score, *_ in tracker.update(Boxes(boxes, (1, 1)), None):
                    stream.write(mot_line(t, x, y, r, b, tid, score))
        refinds += [(name, f, tid) for f, tid in getattr(tracker, "refind_log", [])]
    with (out / "refind.csv").open("w", newline="") as f:
        csv.writer(f).writerows([("sequence", "frame", "track_id"), *refinds])
    lengths = {name: len(seq.boxes) for name, seq in data.items()}
    (out / "lengths.json").write_text(json.dumps(lengths))
    combined = evaluate(out, lengths, row, benchmark)[-1]
    keys, values = (out / "evaluation" / row / "pedestrian_summary.txt").read_text().splitlines()
    extra = dict(zip(keys.split(), values.split()))
    return dict(row=row, **combined, DetA=float(extra["DetA"]), AssA=float(extra["AssA"]), refinds=len(refinds))


PARITY = {"B0": TrackerConfig(reid=False), "B1": TrackerConfig(),
          "P1": TrackerConfig(motion=True), "P2": TrackerConfig(protection=True),
          "P3": TrackerConfig(motion=True, protection=True)}


def parity():
    """With F1 forced to 30 fps and no veto/CMC/re-find, reproduce results/association/*/tracks exactly."""
    out = ROOT / "runs/v2/parity"
    bad = []
    for row, cfg in PARITY.items():
        run(CACHE / "old640/test", row, cfg, out / row, "test", force_fps=30)
        for ref in sorted((ROOT / "results/association" / row / "tracks").glob("*.txt")):
            mine = out / row / "trackers" / row / "data" / ref.name
            if mine.read_text() != ref.read_text():
                bad.append(f"{row}/{ref.name}")
    if bad:
        raise SystemExit(f"PARITY FAILED {bad}")
    print("PARITY OK", *PARITY)


F2_GRID = [(h, n) for h in (.25, .35, .45, .55) for n in (h, h + .1, h + .2) if n <= .75 + 1e-9]
F2_GRID = [(round(h, 2), round(n, 2)) for h, n in F2_GRID]
RHO_GRID = (1., 2., 3.)
GAP_GRID = (10, 20)


def choose(rows):
    """Tie-break: HOTA, then IDF1, then fewer IDSW."""
    return max(rows, key=lambda r: (r["HOTA"], r["IDF1"], -r["IDSW"]))


def tag_of(cache):
    return Path(cache).parent.name


def locks_for(tag):
    """Every lock written so far for this cache tag (F2, calibration, rho, gap)."""
    folder = RESULTS / tag
    locks = {}
    for name in ("f2_locked.json", "calibration.json", "rho_locked.json", "gap_locked.json"):
        if (folder / name).exists():
            locks.update(json.loads((folder / name).read_text()))
    return locks


def save(tag, step, rows, best):
    folder = RESULTS / tag
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{step}_tune.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (folder / f"{step}_locked.json").write_text(json.dumps(best, indent=2))
    print("LOCK", step, json.dumps(best))


def require_tune(cache):
    """Selection and calibration may only ever read the tune half (spec anti-goal: selecting on test)."""
    if Path(cache).name != "tune":
        raise ValueError(f"selection/calibration must use a tune cache, got {cache}")


def select(step, cache):
    require_tune(cache)
    tag, locks = tag_of(cache), locks_for(tag_of(cache))
    work = ROOT / "runs/v2/select" / tag / step
    rows = []
    if step == "f2":
        for h, n in F2_GRID:
            r = run(cache, "B0", config_for("B0", dict(track_high=h, new_track=n)), work / f"{h}_{n}", "tune")
            rows.append(dict(track_high=h, new_track=n, **r))
        best = choose(rows)
        save(tag, step, rows, dict(track_high=best["track_high"], new_track=best["new_track"], f2_source=str(cache)))
    elif step == "rho":
        for rho in RHO_GRID:
            cfg = config_for("B1p_refind", dict(locks, rho=rho))
            rows.append(dict(rho=rho, **run(cache, "B1p_refind", cfg, work / str(rho), "tune")))
        save(tag, step, rows, dict(rho=choose(rows)["rho"], rho_source=str(cache)))
    else:
        base = run(cache, "B0", config_for("B0", locks), work, "tune")
        lengths = {name: len(seq.boxes) for name, seq in load_split(cache).items()}
        rows.append(dict(gap=0, **base))
        for g in GAP_GRID:
            method = f"B0_G{g}"
            interpolate_dir(work / "trackers/B0/data", work / "trackers" / method / "data", g)
            rows.append(dict(gap=g, **evaluate(work, lengths, method)[-1]))
        rows = [{k: v for k, v in r.items() if k not in ("DetA", "AssA", "refinds", "row")} for r in rows]
        save(tag, step, rows, dict(gap=choose(rows[1:])["gap"], gain_hota=choose(rows[1:])["HOTA"] - rows[0]["HOTA"],
                                   gap_source=str(cache)))


TABLE_FIELDS = ["row", "HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "CLR_FP", "CLR_FN", "Frag", "refinds"]


def preflight(cache, tag, rows, locks, offline, cmc_dir):
    """Every check that can fail runs before any run-once folder is created."""
    folder = RESULTS / tag
    targets = [*rows, *(f"{r}_interp" for r in rows if offline and r in ("B0", "P3p"))]
    for name in targets:
        if (folder / name).exists():
            raise FileExistsError(folder / name)
    need = {"track_high", "new_track"}
    for row in rows:
        flags = VARIANTS[row]
        if flags.get("reid", True):
            need.add("tau_veto")
        if flags.get("refind"):
            need |= {"tau_refind", "rho"}
    if offline:
        need.add("gap")
    missing = sorted(k for k in need if locks.get(k) is None)
    if missing:
        raise ValueError(f"missing locks for {tag}: {missing}")
    configs = {row: config_for(row, locks) for row in rows}
    data = load_split(cache)
    benchmark = "MOT20" if next(iter(data)).startswith("MOT20") else "MOT17"
    if any(cfg.cmc for cfg in configs.values()):
        folder_cmc = Path(cmc_dir or CACHE.parent / "cmc" / benchmark / Path(cache).name)
        for name, seq in data.items():
            path = folder_cmc / f"{name}.npz"
            if not path.exists():
                raise FileNotFoundError(path)
            with np.load(path) as z:
                if len(z["H"]) != len(seq.boxes):
                    raise ValueError(f"CMC length mismatch: {path}")
    return configs


def append_table(folder, results):
    path = folder / "table.csv"
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TABLE_FIELDS, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerows(results)


def final(cache, tag, rows, locks=None, offline=False, cmc_dir=None, locks_from=None):
    """Run-once test rows into results/v2/{tag}/{row}/ (never overwritten); append each to table.csv as it finishes."""
    cache = Path(cache)
    locks = locks_for(locks_from or tag) if locks is None else locks
    configs = preflight(cache, tag, rows, locks, offline, cmc_dir)
    folder = RESULTS / tag
    folder.mkdir(parents=True, exist_ok=True)
    results = []
    for row in rows:
        out = folder / row
        r = run(cache, row, configs[row], out, cache.name, cmc_dir=cmc_dir)
        shutil.copytree(out / "trackers" / row / "data", out / "tracks")
        (out / "locks_used.json").write_text(json.dumps(dict(locks, locks_from=locks_from or tag), indent=2))
        done = [dict(r, row=DISPLAY[row])]
        if offline and row in ("B0", "P3p"):
            method, side = f"{row}_interp", folder / f"{row}_interp"
            shutil.copytree(out / "gt", side / "gt")
            interpolate_dir(out / "trackers" / row / "data", side / "trackers" / method / "data", locks["gap"])
            shutil.copytree(side / "trackers" / method / "data", side / "tracks")
            lengths = json.loads((out / "lengths.json").read_text())
            (side / "lengths.json").write_text(json.dumps(lengths))
            done.append(dict(evaluate(side, lengths, method)[-1], row=f"{DISPLAY[row]} + interp (offline)"))
        append_table(folder, done)
        results += done
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["parity", "f2", "rho", "gap", "final", "mot20"])
    parser.add_argument("--cache", type=Path, default=CACHE / "old640/tune")
    parser.add_argument("--tag")
    parser.add_argument("--rows", nargs="+")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--cmc", type=Path)
    parser.add_argument("--locks-from", help="tag whose tune locks are used (final: default --tag; mot20: default new)")
    args = parser.parse_args()
    if args.command == "parity":
        parity()
    elif args.command == "final":
        final(args.cache, args.tag, args.rows, offline=args.offline, cmc_dir=args.cmc, locks_from=args.locks_from)
    elif args.command == "mot20":
        final(args.cache, args.tag or "mot20", ["B0", "P3p"], locks_from=args.locks_from or "new",
              cmc_dir=args.cmc or CACHE.parent / "cmc/MOT20/all")
    else:
        select(args.command, args.cache)


if __name__ == "__main__":
    main()
