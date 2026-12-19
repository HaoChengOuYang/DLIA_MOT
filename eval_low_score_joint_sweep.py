"""Tune Kalman and OSNet gates jointly for newly admitted low scores."""
import csv
import json
from functools import partial
from itertools import product

from eval_low_score import BASE, run
from eval_low_score_appearance import AppearanceGatedP3
from eval_low_score_appearance_sweep import OUT as PREVIOUS, qualifies
from eval_low_score_position import GATE, METRICS
from eval_tile_fusion import settings
from eval_tiles import ROOT, WEIGHTS, WEIGHT_SHA, cv2, digest, torch
from optimize import write


OUT = ROOT / "results/low_score_joint_sweep"
POSITIONS = (2.3026, 4.6052, GATE, 9.2103)
COSINES = (.65, .675, .70, .725, .75)
REFERENCE = GATE, .70


def main():
    if digest(WEIGHTS) != WEIGHT_SHA:
        raise ValueError("Wrong YOLO11m checkpoint")
    torch.set_num_threads(1)
    cv2.setNumThreads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    lock = json.loads((ROOT / "results/tile_fusion/locked.json").read_text())
    cfg, assoc, fast, downscale, shared = settings(lock, lock["detector"])
    previous = json.loads((PREVIOUS / "locked.json").read_text())
    protocol = previous["protocol"]
    if any(protocol[k] != v for k, v in shared.items()) or previous["mahalanobis_squared_max"] != GATE:
        raise ValueError("Locked detector or P3 settings changed")

    def evaluate(split, pairs):
        sweep = {(p, c): partial(AppearanceGatedP3, min_cosine=c, max_position_distance=p) for p, c in pairs}
        return run(split, ((BASE, BASE),), cfg, assoc, fast, downscale, protocol, appearance_sweep=sweep)

    tune = evaluate("tune", product(POSITIONS, COSINES))
    write(OUT / "tune.csv", tune)
    overall = {(r["position_max"], r["cosine_min"]): r for r in tune if r["sequence"] == "COMBINED_SEQ"}
    base = overall[None, None]
    with (PREVIOUS / "tune.csv").open(newline="") as stream:
        ref = next(r for r in csv.DictReader(stream) if r["sequence"] == "COMBINED_SEQ" and r["cosine_min"] == "0.7")
    for row, archived in ((base, previous["baseline"]), (overall[REFERENCE], ref)):
        if any(float(row[k]) != float(archived[k]) for k in METRICS):
            raise ValueError("Archived tune control did not reproduce")
    treatments = [overall[pair] for pair in product(POSITIONS, COSINES)]
    eligible = [r for r in treatments if qualifies(r, base)]
    rank = lambda r: (r["HOTA"], r["heavy_matched"], -r["CLR_FP"], r["cosine_min"], -r["position_max"])
    selected = max(eligible, key=rank, default=None)
    summary = dict(protocol=protocol, position_candidates=POSITIONS, cosine_candidates=COSINES,
                   baseline=base, previous_070=overall[REFERENCE], best_tune=max(treatments, key=rank),
                   eligible_count=len(eligible), selected=selected)
    (OUT / "locked.json").write_text(json.dumps(summary, indent=2) + "\n")
    if selected is not None:
        heldout = []
        for split in ("test", "mot20"):
            heldout.extend(evaluate(split, [(selected["position_max"], selected["cosine_min"])]))
            write(OUT / "heldout.csv", heldout)


if __name__ == "__main__":
    main()
