"""Tune only: every ReID row with and without the appearance veto, on two detectors. Writes under runs/v2/diag_tune."""
import json, sys
from dataclasses import replace
sys.path.insert(0, "C:/dev/DLIA_MOT")
from replay_v2 import locks_for, run
from tracker_v2 import config_for
from diagnostics_v2 import camera_groups

ROWS = ["B1p", "P2", "B1p_refind", "P2p", "B1p_CMC", "B1p_CMC_refind", "P3p"]
res = {}
for tag in ("ch_mot17_yolo11m_960", "old640"):
    locks = locks_for(tag)
    cache = f"C:/dev/DLIA_MOT/runs/v2/cache/{tag}/tune"
    for row in ["B0"] + ROWS:
        for veto in ((True,) if row == "B0" else (True, False)):
            cfg = config_for(row, locks)
            if not veto:
                cfg = replace(cfg, veto=None)
            name = f"{tag}/{row}{'' if veto else '_noveto'}"
            out = f"C:/dev/DLIA_MOT/runs/v2/diag_tune/{name}"
            r = run(cache, row, cfg, out, "tune", cmc_dir="C:/dev/DLIA_MOT/runs/v2/cmc/MOT17/tune")
            per = {}
            import csv
            for q in csv.DictReader(open(f"{out}/metrics.csv")):
                per[q.get("sequence", "")] = q
            res[name] = {k: r[k] for k in ("HOTA", "AssA", "IDF1", "IDSW", "refinds")}
            res[name]["per_seq"] = {s: float(q["HOTA"]) for s, q in per.items() if s and s != "COMBINED_SEQ" and "HOTA" in q}
            print(name, res[name]["HOTA"], flush=True)
print("NOVETO", json.dumps(res))
