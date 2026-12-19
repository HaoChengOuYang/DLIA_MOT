"""Tune-only diagnosis of PROP 1 / PROP 2 on the 11m cache. Writes nothing under results/."""
import json, sys
from collections import Counter
from dataclasses import replace
sys.path.insert(0, "C:/dev/DLIA_MOT")
import replay_v2
from replay_v2 import locks_for, run
from tracker_v2 import config_for, VARIANTS, DISPLAY
from diagnostics_v2 import camera_groups

TAG = "ch_mot17_yolo11m_960"
CACHE = f"C:/dev/DLIA_MOT/runs/v2/cache/{TAG}/tune"
OUT = "C:/dev/DLIA_MOT/runs/v2/diag_tune"
locks = locks_for(TAG)
made = []
orig = replay_v2.make_tracker
def keep(cfg):
    t = orig(cfg); made.append(t); return t
replay_v2.make_tracker = keep

rows = {r: config_for(r, locks) for r in VARIANTS}
rows["B1_noveto"] = replace(config_for("B1p", locks), veto=None)
rows["P2_noveto"] = replace(config_for("P2", locks), veto=None)
rows["P1_noveto"] = replace(config_for("P1", locks), veto=None)
res = {}
for name, cfg in rows.items():
    made.clear()
    r = run(CACHE, name, cfg, f"{OUT}/{name}", "tune")
    counts = Counter()
    for t in made:
        counts.update(getattr(t, "counts", {}))
    lengths = json.load(open(f"{OUT}/{name}/lengths.json"))
    groups = {g["group"]: g["HOTA"] for g in camera_groups(f"{OUT}/{name}", lengths, name)}
    res[name] = dict(HOTA=r["HOTA"], AssA=r["AssA"], DetA=r["DetA"], IDF1=r["IDF1"], IDSW=r["IDSW"],
                     refinds=r["refinds"], static=groups.get("static"), moving=groups.get("moving"), counts=dict(counts))
print("TUNE_DIAG", json.dumps(res))
