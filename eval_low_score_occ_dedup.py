"""Test occlusion-triggered + high-score-deduplicated low-score recovery on MOT17 tune.

Fixes Kalman squared Mahalanobis gate at 2.3026 and OSNet cosine gate at 0.70
(the highest-HOTA pair from results/low_score_joint_sweep/), and sweeps:
  - occ_ioa_min : (0.0, 0.15, 0.25)  -- track predicted box max IoA with high-conf boxes
  - dup_iou_max : (0.50, 0.65, 1.0)  -- reject low-score dets with IoU >= cutoff vs high-conf boxes

Reuses shared runs/low_score_recovery/tune/ caches and exact promotion rule.
"""
import argparse
import json
from functools import partial
from itertools import product

import numpy as np

from eval_low_score import BASE, run
from eval_low_score_appearance import AppearanceGatedP3
from eval_low_score_appearance_sweep import qualifies
from eval_low_score_joint_sweep import OUT as JOINT_OUT
from eval_low_score_position import METRICS
from eval_tile_fusion import settings
from eval_tiles import ROOT, WEIGHTS, WEIGHT_SHA, cv2, digest, torch
from optimize import write

OUT = ROOT / "results/low_score_occ_dedup"
FIXED_POS = 2.3026
FIXED_COS = 0.70
OCC_IOAS = (0.0, 0.15, 0.25)
DUP_IOUS = (0.50, 0.65, 1.0)


class OccDedupAppearanceGatedP3(AppearanceGatedP3):
    def __init__(self, *args, occ_ioa_min=0.0, dup_iou_max=1.0, **kwargs):
        super().__init__(*args, min_cosine=FIXED_COS, max_position_distance=FIXED_POS, **kwargs)
        self.occ_ioa_min = float(occ_ioa_min)
        self.dup_iou_max = float(dup_iou_max)
        self._high_xyxy = np.empty((0, 4), dtype=np.float32)

    def update(self, boxes, image):
        if len(boxes):
            confs = np.asarray(boxes.conf, dtype=np.float32)
            xyxy = np.asarray(boxes.xyxy, dtype=np.float32).reshape(-1, 4)
            self._high_xyxy = xyxy[confs >= self.args.track_high_thresh]
        else:
            self._high_xyxy = np.empty((0, 4), dtype=np.float32)
        return super().update(boxes, image)

    def restrict_extra(self, costs, tracks, detections):
        super().restrict_extra(costs, tracks, detections)
        extra = np.array([d.score <= BASE for d in detections])
        if not np.any(extra):
            return
        high = self._high_xyxy
        if len(high) == 0:
            if self.occ_ioa_min > 0.0:
                costs[:, extra] = 1.0
            return

        if self.dup_iou_max < 1.0:
            extra_idx = np.flatnonzero(extra)
            det_tlwh = np.stack([detections[j].tlwh for j in extra_idx]).astype(np.float32)
            det_xy = np.column_stack([det_tlwh[:, :2], det_tlwh[:, :2] + det_tlwh[:, 2:]])
            lt = np.maximum(det_xy[:, None, :2], high[None, :, :2])
            rb = np.minimum(det_xy[:, None, 2:], high[None, :, 2:])
            inter = np.maximum(0.0, rb - lt).prod(axis=2)
            da = np.maximum(1e-9, det_tlwh[:, 2] * det_tlwh[:, 3])
            ha = np.maximum(1e-9, (high[:, 2] - high[:, 0]) * (high[:, 3] - high[:, 1]))
            iou = inter / np.maximum(da[:, None] + ha[None, :] - inter, 1e-9)
            dup_mask = iou.max(axis=1) >= self.dup_iou_max
            if np.any(dup_mask):
                costs[:, extra_idx[dup_mask]] = 1.0

        if self.occ_ioa_min > 0.0 and len(tracks):
            tr_tlwh = np.stack([t.tlwh for t in tracks]).astype(np.float32)
            tr_xy = np.column_stack([tr_tlwh[:, :2], tr_tlwh[:, :2] + tr_tlwh[:, 2:]])
            lt = np.maximum(tr_xy[:, None, :2], high[None, :, :2])
            rb = np.minimum(tr_xy[:, None, 2:], high[None, :, 2:])
            inter = np.maximum(0.0, rb - lt).prod(axis=2)
            ta = np.maximum(1e-9, tr_tlwh[:, 2] * tr_tlwh[:, 3])
            ioa = inter / ta[:, None]
            not_occ = ioa.max(axis=1) < self.occ_ioa_min
            if np.any(not_occ):
                costs[np.ix_(not_occ, extra)] = 1.0


def relabel(raw_rows):
    rows = []
    for r in raw_rows:
        row = dict(r)
        row["occ_ioa_min"] = row.pop("position_max")
        row["dup_iou_max"] = row.pop("cosine_min")
        row["fixed_position_max"] = FIXED_POS if row["occ_ioa_min"] is not None else None
        row["fixed_cosine_min"] = FIXED_COS if row["occ_ioa_min"] is not None else None
        rows.append(row)
    return rows


def run_heldout(selected, cfg, assoc, fast, downscale, protocol):
    sel_occ = float(selected["occ_ioa_min"])
    sel_dup = float(selected["dup_iou_max"])
    sweep = {(sel_occ, sel_dup): partial(OccDedupAppearanceGatedP3, occ_ioa_min=sel_occ, dup_iou_max=sel_dup)}
    heldout = []
    for split in ("test", "mot20"):
        raw = run(split, ((BASE, BASE),), cfg, assoc, fast, downscale, protocol, appearance_sweep=sweep)
        split_rows = relabel(raw)
        heldout.extend(split_rows)
        write(OUT / "heldout.csv", heldout)
        comb = [r for r in split_rows if r["sequence"] == "COMBINED_SEQ"]
        base_r = next(r for r in comb if r["occ_ioa_min"] is None)
        trt_r = next(r for r in comb if r["occ_ioa_min"] is not None)
        print(f"\n=== HELDOUT {split.upper()} ===", flush=True)
        for label, r in (("0.10 baseline", base_r), (f"occ>={sel_occ:.2f} dup<{sel_dup:.2f}", trt_r)):
            print(
                f"{label:20s} | heavy={r['heavy_matched']}/{r['heavy_gt']} ({r['heavy_recall_pct']:.4f}%) "
                f"FP={r['CLR_FP']} DetA={r['DetA']:.4f} HOTA={r['HOTA']:.4f} "
                f"IDF1={r['IDF1']:.4f} MOTA={r['MOTA']:.4f} IDSW={r['IDSW']}",
                flush=True,
            )
        print(
            f"DELTAS               | heavy={trt_r['heavy_matched']-base_r['heavy_matched']:+d} "
            f"FP={trt_r['CLR_FP']-base_r['CLR_FP']:+d} DetA={trt_r['DetA']-base_r['DetA']:+.4f} "
            f"HOTA={trt_r['HOTA']-base_r['HOTA']:+.4f} IDF1={trt_r['IDF1']-base_r['IDF1']:+.4f} "
            f"MOTA={trt_r['MOTA']-base_r['MOTA']:+.4f} IDSW={trt_r['IDSW']-base_r['IDSW']:+d}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heldout-only", action="store_true")
    args = parser.parse_args()

    if digest(WEIGHTS) != WEIGHT_SHA:
        raise ValueError("Wrong YOLO11m checkpoint")
    torch.set_num_threads(1)
    cv2.setNumThreads(2)
    OUT.mkdir(parents=True, exist_ok=True)

    lock = json.loads((ROOT / "results/tile_fusion/locked.json").read_text())
    cfg, assoc, fast, downscale, shared = settings(lock, lock["detector"])
    joint = json.loads((JOINT_OUT / "locked.json").read_text())
    protocol = joint["protocol"]
    if any(protocol[k] != v for k, v in shared.items()):
        raise ValueError("Locked detector or P3 settings changed")

    if args.heldout_only:
        saved = json.loads((OUT / "locked.json").read_text(encoding="utf-8"))
        if saved.get("selected") is None:
            raise ValueError("No selected arm in locked.json")
        run_heldout(saved["selected"], cfg, assoc, fast, downscale, saved["protocol"])
        return

    sweep = {
        (occ, dup): partial(OccDedupAppearanceGatedP3, occ_ioa_min=occ, dup_iou_max=dup)
        for occ, dup in product(OCC_IOAS, DUP_IOUS)
    }
    raw_rows = run("tune", ((BASE, BASE),), cfg, assoc, fast, downscale, protocol, appearance_sweep=sweep)
    rows = relabel(raw_rows)
    write(OUT / "tune.csv", rows)

    overall = {(r["occ_ioa_min"], r["dup_iou_max"]): r for r in rows if r["sequence"] == "COMBINED_SEQ"}
    base = overall[(None, None)]
    joint_ctrl = overall[(0.0, 1.0)]

    for actual, archived, label in (
        (base, joint["baseline"], "0.10 baseline"),
        (joint_ctrl, joint["best_tune"], "2.3026/0.70 control"),
    ):
        for k in METRICS:
            if float(actual[k]) != float(archived[k]):
                raise ValueError(f"{label} mismatch on {k}: {actual[k]} != {archived[k]}")

    treatments = [overall[p] for p in product(OCC_IOAS, DUP_IOUS)]
    eligible = [r for r in treatments if qualifies(r, base)]
    rank = lambda r: (r["HOTA"], r["heavy_matched"], -r["CLR_FP"], r["occ_ioa_min"], -r["dup_iou_max"])
    selected = max(eligible, key=rank, default=None)
    best_tune = max(treatments, key=rank)

    summary = {
        "protocol": protocol,
        "fixed_position_max": FIXED_POS,
        "fixed_cosine_min": FIXED_COS,
        "occ_ioa_candidates": OCC_IOAS,
        "dup_iou_candidates": DUP_IOUS,
        "baseline": base,
        "joint_control": joint_ctrl,
        "best_tune": best_tune,
        "eligible_count": len(eligible),
        "selected": selected,
    }
    (OUT / "locked.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== LOW-SCORE OCCLUSION + DEDUP SWEEP (MOT17 TUNE) ===")
    print(f"0.10 baseline: heavy={base['heavy_matched']}/{base['heavy_gt']} ({base['heavy_recall_pct']:.4f}%) FP={base['CLR_FP']} DetA={base['DetA']:.4f} HOTA={base['HOTA']:.4f}")
    for occ, dup in product(OCC_IOAS, DUP_IOUS):
        r = overall[(occ, dup)]
        print(
            f"occ>={occ:.2f} dup<{dup:.2f} | heavy={r['heavy_matched']}/{r['heavy_gt']} ({r['heavy_recall_pct']:.4f}%) "
            f"FP={r['CLR_FP']:4d} DetA={r['DetA']:.4f} HOTA={r['HOTA']:.4f} dHOTA={r['HOTA']-base['HOTA']:+.4f} "
            f"pass={qualifies(r, base)}",
            flush=True,
        )
    print(f"ELIGIBLE={len(eligible)}/9 | SELECTED={selected is not None}", flush=True)

    if selected is not None:
        run_heldout(selected, cfg, assoc, fast, downscale, protocol)


if __name__ == "__main__":
    main()
