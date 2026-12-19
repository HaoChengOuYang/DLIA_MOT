"""Sweep the position-gated OSNet match threshold on MOT17 tune."""
import json
from functools import partial

from eval_low_score import BASE, run
from eval_low_score_appearance import AppearanceGatedP3, MIN_COSINE, OUT as PREVIOUS
from eval_low_score_position import GATE, METRICS
from eval_tile_fusion import settings
from eval_tiles import ROOT, WEIGHTS, WEIGHT_SHA, cv2, digest, torch
from optimize import write


OUT = ROOT / "results/low_score_appearance_sweep"
GRID = (.60, .65, .70, .75, .80, .85, .90)


def qualifies(row, baseline):
    return (row["HOTA"] >= baseline["HOTA"] + .05 and row["DetA"] >= baseline["DetA"]
            and row["heavy_matched"] > baseline["heavy_matched"]
            and row["CLR_FP"] <= baseline["CLR_FP"] * 1.10)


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
    if (any(protocol[k] != v for k, v in shared.items()) or previous["mahalanobis_squared_max"] != GATE
            or previous["cosine_min"] != MIN_COSINE):
        raise ValueError("Locked P3, detector, position gate or reference threshold changed")

    def evaluate(split, thresholds):
        sweep = {cutoff: partial(AppearanceGatedP3, min_cosine=cutoff) for cutoff in thresholds}
        return run(split, ((BASE, BASE),), cfg, assoc, fast, downscale, protocol, appearance_sweep=sweep)

    tune = evaluate("tune", GRID)
    write(OUT / "tune.csv", tune)
    overall = {row["cosine_min"]: row for row in tune if row["sequence"] == "COMBINED_SEQ"}
    base, ref = overall[None], overall[MIN_COSINE]
    for row, archived in ((base, previous["baseline"]), (ref, previous["appearance"])):
        if any(row[k] != archived[k] for k in METRICS):
            raise ValueError("Reference trim did not reproduce the archived tune result")
    eligible = [overall[c] for c in GRID if qualifies(overall[c], base)]
    best = max(eligible, default=None, key=lambda r: (r["HOTA"], r["heavy_matched"],
                                                     -r["CLR_FP"], r["cosine_min"]))
    (OUT / "locked.json").write_text(json.dumps(dict(protocol=protocol, cosine_candidates=GRID,
        baseline=base, fixed_080=ref, selected=best, mahalanobis_squared_max=GATE), indent=2) + "\n")
    if best is not None:
        heldout = []
        for split in ("test", "mot20"):
            heldout.extend(evaluate(split, sorted({MIN_COSINE, best["cosine_min"]})))
            write(OUT / "heldout.csv", heldout)


if __name__ == "__main__":
    main()
