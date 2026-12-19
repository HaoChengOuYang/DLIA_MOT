"""Direction 3: 2-frame confirmed lost-ID recovery (refind_2f) vs 1-frame (refind_1f) and control.

Uses immutable Experiment D caches (YOLO11s@960, OSNet, GMC sparseOptFlow d4)
and the locked tau=0.20 gates from results/refind/locked.json.
"""
import csv
import json
import shutil
from collections import defaultdict
from contextlib import ExitStack

import numpy as np
from ultralytics.trackers.basetrack import TrackState

from detector_modes import CHUNK, configs, load_chunk
from eval_b0 import evaluate
from eval_refind import GATES, audit_events, split_inputs
from exp_d_cmc import CMCConditionalTracker
from optimize import write
from refind import RefindTracker, unambiguous_pairs
from run_b1 import ROOT, Boxes

WORK = ROOT / "runs/refind_2f"
OUT = ROOT / "results/refind_2f"
REFIND_OUT = ROOT / "results/refind"


class TwoFrameRefindTracker(RefindTracker):
    """Require a lost-track candidate to match unambiguously on 2 consecutive frames before reattaching."""

    def __init__(self, cfg, tau, **kwargs):
        super().__init__(cfg, tau, **kwargs)
        # track_id -> (first_frame, first_dist, first_center_h, first_ratio)
        self.pending_candidates = {}

    def _init_new_tracks(self, u_detection, detections, activated, refind=None):
        # Prune stale pending entries older than previous frame
        self.pending_candidates = {
            tid: meta for tid, meta in self.pending_candidates.items()
            if meta[0] >= self.frame_id - 1
        }
        pending = [j for j in u_detection if detections[j].score >= self.args.new_track_thresh]
        lost = [
            t for t in self.lost_stracks
            if t.state == TrackState.Lost
            and self.min_missing <= self.frame_id - t.end_frame - 1 < self.max_frames_lost
            and t.track_id in self.memory
        ]
        if not pending or not lost:
            return super(RefindTracker, self)._init_new_tracks(u_detection, detections, activated, refind)

        dets = [detections[j] for j in pending]
        features = self.features[[d.idx for d in dets]]
        templates = np.stack([self.memory[t.track_id] for t in lost])
        pred = np.stack([t.mean[:4] for t in lost])
        xywh = np.stack([d.xywh for d in dets])
        height = np.maximum(pred[:, 3:4], 1e-6)
        center = np.linalg.norm(pred[:, None, :2] - xywh[None, :, :2], axis=2) / height
        ratio = xywh[None, :, 3] / height
        low, high = self.height_ratio
        allowed = (
            (center <= self.radius)
            & (ratio >= low)
            & (ratio <= high)
            & np.any(features, axis=1)
        )
        distances = 1 - np.clip(templates @ features.T, -1, 1)
        cost = np.where(allowed, distances, np.inf)

        consumed = set()
        for i, j in unambiguous_pairs(cost, self.tau, self.margin):
            track, detection = lost[i], dets[j]
            tid = track.track_id
            prev = self.pending_candidates.get(tid)
            if prev is not None and prev[0] == self.frame_id - 1:
                first_frame, first_dist, _, _ = prev
                self.events.append(dict(
                    frame=self.frame_id,
                    previous_frame=track.end_frame,
                    first_candidate_frame=first_frame,
                    confirm_delay_frames=1,
                    track_id=tid,
                    detection_index=detection.idx,
                    missing_frames=self.frame_id - track.end_frame - 1,
                    cosine_distance=round(float(cost[i, j]), 6),
                    first_cosine_distance=round(float(first_dist), 6),
                    center_in_heights=round(float(center[i, j]), 6),
                    height_ratio=round(float(ratio[i, j]), 6),
                ))
                self._apply_match(track, detection, activated, refind)
                del self.pending_candidates[tid]
                consumed.add(pending[j])
            else:
                # Hold for 1 frame without spawning a new track ID
                self.pending_candidates[tid] = (
                    self.frame_id,
                    float(cost[i, j]),
                    float(center[i, j]),
                    float(ratio[i, j]),
                )
                consumed.add(pending[j])

        return super(RefindTracker, self)._init_new_tracks(
            [j for j in u_detection if j not in consumed],
            detections,
            activated,
            refind,
        )


def run_split(split, tau, cfg, policy, fast):
    benchmark, specs, baseline, warps, cache = split_inputs(split)
    lengths = {name: n for name, n, _ in specs}
    expected = {"tune": 532, "test": 2659, "mot20": 8931}
    if sum(lengths.values()) != expected[split]:
        raise ValueError(f"Unexpected frame total for {split}")

    arm_names = ("control", "refind_1f", "refind_2f")
    arms = {a: WORK / split / a for a in arm_names}
    for arm_dir in arms.values():
        shutil.copytree(baseline / "gt", arm_dir / "gt", dirs_exist_ok=True)
        (arm_dir / "trackers/P3/data").mkdir(parents=True, exist_ok=True)

    cases = []
    for name, length, first in specs:
        print(f"[{split}] replay {name} ({length} frames)", flush=True)
        transforms = np.load(warps / f"{name}.npy", allow_pickle=False)
        if transforms.shape != (length, 2, 3):
            raise ValueError(f"Unexpected warp shape for {name}")
        paths = {a: arms[a] / "trackers/P3/data" / f"{name}.txt" for a in arm_names}
        trackers = {
            "control": CMCConditionalTracker(cfg, **fast),
            "refind_1f": RefindTracker(cfg, tau, **GATES, **fast),
            "refind_2f": TwoFrameRefindTracker(cfg, tau, **GATES, **fast),
        }
        for tr in trackers.values():
            tr.policy_name = policy
        chunks = [(0, length, cache / f"{name}_960.npz")] if split == "tune" else [
            (lo, min(CHUNK, length - lo), cache / f"{name}_{lo + 1:06}.npz")
            for lo in range(0, length, CHUNK)
        ]
        with ExitStack() as stack:
            streams = {a: stack.enter_context(paths[a].open("w")) for a in arm_names}
            for lo, count, path in chunks:
                boxes, vectors, offsets = load_chunk(path, count)
                boxes.flags.writeable = vectors.flags.writeable = False
                for i in range(count):
                    frame = lo + i + 1
                    sl = slice(offsets[i], offsets[i + 1])
                    det = Boxes(boxes[sl], (1, 1))
                    for a, tr in trackers.items():
                        tr.features = vectors[sl]
                        tr.current_warp = transforms[frame - 1]
                        for x, y, r, b, tid, score, *_ in tr.update(det, None):
                            streams[a].write(f"{frame},{int(tid)},{x:.4f},{y:.4f},{r-x:.4f},{b-y:.4f},{score:.6f},-1,-1,-1\n")

        expected_track = baseline / "trackers/P3/data" / f"{name}.txt"
        if paths["control"].read_text() != expected_track.read_text():
            raise RuntimeError(f"Control parity failed for {split}/{name}")

        gt_path = baseline / "gt" / name / "gt/gt.txt"
        for a in ("refind_1f", "refind_2f"):
            for ev in audit_events(trackers[a].events, gt_path, paths["control"], paths[a]):
                row = dict(
                    split=split,
                    arm=a,
                    tau=tau,
                    sequence=name,
                    source_frame=first + ev["frame"] - 1,
                    previous_source_frame=first + ev["previous_frame"] - 1,
                    **ev,
                )
                row.setdefault("first_candidate_frame", ev["frame"])
                row.setdefault("confirm_delay_frames", 0)
                row.setdefault("first_cosine_distance", ev["cosine_distance"])
                cases.append(row)

    metrics = []
    for a in arm_names:
        arm_dir = arms[a]
        rows = evaluate(arm_dir, lengths, "P3", benchmark)
        with (arm_dir / "evaluation/P3/pedestrian_detailed.csv").open(newline="") as stream:
            detail = {row["seq"]: row for row in csv.DictReader(stream)}
        for row in rows:
            key = "COMBINED" if row["sequence"] == "COMBINED_SEQ" else row["sequence"]
            metrics.append(dict(
                split=split,
                arm=a,
                **row,
                AssA=round(100 * float(detail[key]["AssA___AUC"]), 4),
            ))
    return metrics, cases


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = json.loads((REFIND_OUT / "locked.json").read_text(encoding="utf-8"))
    tau = float(lock["tau"])
    assert tau == 0.20, f"Unexpected locked tau: {tau}"

    cfg, assoc = configs()
    p3 = json.loads((ROOT / "results/exp_c/locked.json").read_text())["P3_fastcond"]
    fast_lock = json.loads((ROOT / "results/fast_reid/locked.json").read_text())
    fast = {k: fast_lock[k] for k in ("clear_iou", "refresh_stride")}
    cfg["tracker"].update({k: p3[k] for k in ("track_high_thresh", "new_track_thresh")})
    cfg["weight"] = p3["weight"]

    all_metrics, all_cases = [], []
    for split in ("tune", "test", "mot20"):
        m, c = run_split(split, tau, cfg, assoc["policy"], fast)
        all_metrics.extend(m)
        all_cases.extend(c)

    # Verify refind_1f reproduces archived results/refind/trackeval.csv
    with (REFIND_OUT / "trackeval.csv").open(newline="", encoding="utf-8") as f:
        archived = {
            (r["split"], r["sequence"]): r
            for r in csv.DictReader(f)
            if r["tau"] == "0.2" or r["tau"] == "0.20"
        }
    for r in all_metrics:
        if r["arm"] == "refind_1f" and r["sequence"] == "COMBINED_SEQ":
            ref = archived[(r["split"], "COMBINED_SEQ")]
            assert abs(r["HOTA"] - float(ref["HOTA"])) < 1e-4, (r, ref)
            assert int(r["IDSW"]) == int(ref["IDSW"]), (r, ref)

    # Build audit summary
    audit_rows = []
    for split in ("tune", "test", "mot20"):
        for arm in ("refind_1f", "refind_2f"):
            evs = [e for e in all_cases if e["split"] == split and e["arm"] == arm]
            same = sum(e["outcome"] == "same_person" for e in evs)
            wrong = sum(e["outcome"] == "wrong_person" for e in evs)
            unres = sum(e["outcome"] == "unresolved" for e in evs)
            judged = same + wrong
            audit_rows.append({
                "split": split,
                "arm": arm,
                "accepted": len(evs),
                "same_person": same,
                "wrong_person": wrong,
                "unresolved": unres,
                "judged": judged,
                "wrong_rate_pct": round(100.0 * wrong / judged, 2) if judged else 0.0,
                "mean_missing_frames": round(float(np.mean([e["missing_frames"] for e in evs])), 2) if evs else 0.0,
                "confirm_delay_frames": 0 if arm == "refind_1f" else 1,
            })

    write(OUT / "trackeval.csv", all_metrics)
    write(OUT / "audit_summary.csv", audit_rows)
    if all_cases:
        write(OUT / "refind_2f_cases.csv", all_cases)

    print("\n=== AUDIT SUMMARY ===")
    for r in audit_rows:
        print(
            f"{r['split']:6s} {r['arm']:10s} | accepted={r['accepted']:3d} same={r['same_person']:2d} "
            f"wrong={r['wrong_person']:2d} unres={r['unresolved']:2d} wrong_rate={r['wrong_rate_pct']:5.2f}% "
            f"delay={r['confirm_delay_frames']}f",
            flush=True,
        )
    print("\n=== TRACKEVAL COMBINED ===")
    for r in all_metrics:
        if r["sequence"] == "COMBINED_SEQ":
            print(
                f"{r['split']:6s} {r['arm']:10s} | HOTA={r['HOTA']:7.4f} AssA={r['AssA']:7.4f} "
                f"IDF1={r['IDF1']:7.4f} MOTA={r['MOTA']:7.4f} IDSW={r['IDSW']:5d}",
                flush=True,
            )


if __name__ == "__main__":
    main()
