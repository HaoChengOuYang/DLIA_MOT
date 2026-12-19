"""Tune and evaluate lost-ID recovery on immutable Experiment D replay inputs."""

import csv
import hashlib
import json
import shutil
from collections import defaultdict
from contextlib import ExitStack

from detector_modes import CHUNK, configs, load_chunk, sequences
from detector_strengthening import windows
from eval_b0 import evaluate
from eval_recovery import match
from exp_d_cmc import CMCConditionalTracker
from optimize import write
from refind import RefindTracker
from run_b1 import ROOT, Boxes

import numpy as np


WORK = ROOT / "runs/refind"
OUT = ROOT / "results/refind"
CANDIDATES = (0.10, 0.15, 0.20)
GATES = dict(radius=1.25, margin=0.05, height_ratio=(0.67, 1.5), min_missing=2)


def audit_events(events, gt_path, control, treatment):
    if not events:
        return []
    frames = {e[k] for e in events for k in ("previous_frame", "frame")}
    gt = np.loadtxt(gt_path, delimiter=",", ndmin=2)
    gt = gt[(gt[:, 6] == 1) & (gt[:, 7] == 1) & np.isin(gt[:, 0], list(frames))]
    by_frame = defaultdict(list)
    for row in gt:
        by_frame[int(row[0])].append(row)
    visibility = {(int(row[0]), int(row[1])): float(row[8]) for row in gt}
    matches = []
    for path in (control, treatment):
        tracks = np.loadtxt(path, delimiter=",", ndmin=2)
        matches.append(match(by_frame, tracks[np.isin(tracks[:, 0], list(frames))]))
    before, after = matches
    gt_for_track = {(frame, track): person for (frame, person), track in after.items()}
    for event in events:
        prev, now, tid = (event[k] for k in ("previous_frame", "frame", "track_id"))
        person, returned = gt_for_track.get((prev, tid)), gt_for_track.get((now, tid))
        outcome = "unresolved" if person is None or returned is None else (
            "same_person" if person == returned else "wrong_person")
        yield dict(**event, outcome=outcome, previous_gt=person, returned_gt=returned,
                   previous_visibility=visibility.get((prev, person)),
                   returned_visibility=visibility.get((now, returned)),
                   control_previous_id=before.get((prev, person)),
                   control_returned_id=before.get((now, returned)),
                   control_previous_person_id_at_return=before.get((now, person)))


def split_inputs(split):
    benchmark = "MOT20" if split == "mot20" else "MOT17"
    exp_d = ROOT / "runs/exp_d"
    if split == "tune":
        return (benchmark, list(windows("tune")), exp_d / "tune_eval/sparseOptFlow_d4",
                exp_d / "warps/tune_d4", ROOT / "runs/exp_c/tune_cache")
    return (benchmark, [(name, n, first) for name, n, first, _ in sequences(benchmark)],
            exp_d / "eval" / benchmark / "P3_fastcond_cmc",
            exp_d / "warps" / f"{benchmark}_d4", ROOT / "runs/exp_b/cache" / benchmark / "960")


def run_split(split, taus, cfg, policy, fast):
    benchmark, specs, baseline, warps, cache = split_inputs(split)
    lengths = {name: n for name, n, _ in specs}
    expected = {"tune": 532, "test": 2659, "mot20": 8931}
    if sum(lengths.values()) != expected[split]:
        raise ValueError(f"Unexpected frame total for {split}")
    arms = {tau: WORK / split / ("control" if tau is None else f"tau_{tau:.2f}") for tau in taus}
    metrics, cases, fingerprints = [], [], []
    for arm in arms.values():
        shutil.copytree(baseline / "gt", arm / "gt", dirs_exist_ok=True)
        (arm / "trackers/P3/data").mkdir(parents=True, exist_ok=True)

    for name, length, first in specs:
        print(f"{split} replay {name} ({length} frames)", flush=True)
        warp_path = warps / f"{name}.npy"
        transforms = np.load(warp_path, allow_pickle=False)
        if transforms.shape != (length, 2, 3):
            raise ValueError(f"Unexpected warp shape at {warp_path}")
        paths = {tau: arm / "trackers/P3/data" / f"{name}.txt" for tau, arm in arms.items()}
        trackers = {tau: (CMCConditionalTracker(cfg, **fast) if tau is None else
                          RefindTracker(cfg, tau, **GATES, **fast)) for tau in taus}
        for tracker in trackers.values():
            tracker.policy_name = policy
        chunks = [(0, length, cache / f"{name}_960.npz")] if split == "tune" else [
            (lo, min(CHUNK, length - lo), cache / f"{name}_{lo + 1:06}.npz")
            for lo in range(0, length, CHUNK)]
        inputs = [warp_path, baseline / "gt" / name / "gt/gt.txt", *(c[2] for c in chunks)]
        for source in inputs:
            with source.open("rb") as stream:
                sha = hashlib.file_digest(stream, "sha256").hexdigest()
            fingerprints.append(dict(split=split, sequence=name, path=source.relative_to(ROOT).as_posix(), sha256=sha))
        with ExitStack() as stack:
            streams = {tau: stack.enter_context(path.open("w")) for tau, path in paths.items()}
            for lo, count, path in chunks:
                boxes, vectors, offsets = load_chunk(path, count)
                boxes.flags.writeable = vectors.flags.writeable = False
                for i in range(count):
                    frame = lo + i + 1
                    sl = slice(offsets[i], offsets[i + 1])
                    det = Boxes(boxes[sl], (1, 1))
                    for tau, tracker in trackers.items():
                        tracker.features = vectors[sl]
                        tracker.current_warp = transforms[frame - 1]
                        for x, y, r, b, tid, score, *_ in tracker.update(det, None):
                            streams[tau].write(f"{frame},{int(tid)},{x:.4f},{y:.4f},{r-x:.4f},{b-y:.4f},{score:.6f},-1,-1,-1\n")
        expected_track = baseline / "trackers/P3/data" / f"{name}.txt"
        if paths[None].read_text() != expected_track.read_text():
            raise RuntimeError(f"Control replay differs from Experiment D for {split}/{name}")
        gt_path = baseline / "gt" / name / "gt/gt.txt"
        for tau in (t for t in taus if t is not None):
            for event in audit_events(trackers[tau].events, gt_path, paths[None], paths[tau]):
                cases.append(dict(split=split, tau=tau, sequence=name,
                                  source_frame=first + event["frame"] - 1,
                                  previous_source_frame=first + event["previous_frame"] - 1, **event))

    for tau, arm in arms.items():
        rows = evaluate(arm, lengths, "P3", benchmark)
        with (arm / "evaluation/P3/pedestrian_detailed.csv").open(newline="") as stream:
            detail = {row["seq"]: row for row in csv.DictReader(stream)}
        for row in rows:
            key = "COMBINED" if row["sequence"] == "COMBINED_SEQ" else row["sequence"]
            metrics.append(dict(split=split, tau="off" if tau is None else tau, **row,
                                AssA=round(100 * float(detail[key]["AssA___AUC"]), 4)))
    return metrics, cases, fingerprints


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, assoc = configs()
    p3 = json.loads((ROOT / "results/exp_c/locked.json").read_text())["P3_fastcond"]
    fast_lock = json.loads((ROOT / "results/fast_reid/locked.json").read_text())
    fast = {k: fast_lock[k] for k in ("clear_iou", "refresh_stride")}
    cfg["tracker"].update({k: p3[k] for k in ("track_high_thresh", "new_track_thresh")})
    cfg["weight"] = p3["weight"]
    replay = (cfg, assoc["policy"], fast)
    metrics, cases, manifest = run_split("tune", (None, *CANDIDATES), *replay)
    candidates = [r for r in metrics if r["sequence"] == "COMBINED_SEQ" and r["tau"] != "off"]
    tau = max(candidates, key=lambda r: (r["HOTA"], -r["tau"]))["tau"]
    lock = dict(tau=tau, candidates=CANDIDATES, gates=GATES, selection_split="MOT17 tune",
                rule="highest combined HOTA among enabled arms, lower tau breaks ties",
                control="Experiment D P3_fastcond_cmc, sparseOptFlow downscale 4")
    (OUT / "locked.json").write_text(json.dumps(lock, indent=2) + "\n")
    print(f"Locked tau={tau:.2f}", flush=True)
    for split in ("test", "mot20"):
        scores, audits, inputs = run_split(split, (None, tau), *replay)
        metrics.extend(scores)
        cases.extend(audits)
        manifest.extend(inputs)
    write(OUT / "trackeval.csv", metrics)
    write(OUT / "inputs.csv", manifest)
    if cases:
        write(OUT / "refind_cases.csv", cases)


if __name__ == "__main__":
    main()
