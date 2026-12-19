"""Tune-only: our v2 rows on the 11m cache at imgsz 960 vs 1280 (same 960 locks, our CMC). Writes only under runs/."""
import csv, json, shutil, sys
from pathlib import Path
sys.path.insert(0, "C:/dev/DLIA_MOT")
from cache_v2 import digest
from replay_v2 import locks_for, run
from tracker_v2 import config_for

ROOT = Path("C:/dev/DLIA_MOT")
SRC = Path("C:/dev/m1280_dl/x/runs/exp_h/tune_cache_m_1280")
C960 = ROOT / "runs/v2/cache/ch_mot17_yolo11m_960/tune"
C1280 = ROOT / "runs/v2/cache/ch_mot17_yolo11m_1280/tune"
if not (C1280 / "manifest.json").exists():
    C1280.mkdir(parents=True, exist_ok=True)
    ref = json.loads((C960 / "manifest.json").read_text())
    for name in ref["lengths"]:
        shutil.copyfile(SRC / f"{name}.npz", C1280 / f"{name}.npz")
    meta = dict(ref["meta"], source="junchengyou exp_h tune_cache_m_1280 (release exp-h-m1280-caches)",
                mode="global1280", osnet="FastEncoder fp16 cuda-graph")
    meta.pop("osnet_sha256", None)
    man = dict(lengths=ref["lengths"], fps=ref["fps"], first=ref["first"],
               sha256={n: digest(C1280 / f"{n}.npz") for n in ref["lengths"]}, meta=meta)
    (C1280 / "manifest.json").write_text(json.dumps(man, indent=2))

locks = locks_for("ch_mot17_yolo11m_960")
ROWS = ["B0", "B1p", "B1p_CMC", "B1p_refind", "B1p_CMC_refind"]
out = {}
for tag, cache in (("960", C960), ("1280", C1280)):
    for row in ROWS:
        d = ROOT / f"runs/v2/tune1280/{tag}/{row}"
        r = run(cache, row, config_for(row, locks), d, "tune")
        per = {}
        with open(d / "evaluation" / row / "pedestrian_detailed.csv") as f:
            for rec in csv.DictReader(f):
                per[rec["seq"]] = round(float(rec["HOTA___AUC"]) * 100, 3)
        out[f"{tag}/{row}"] = dict(HOTA=r["HOTA"], DetA=r["DetA"], AssA=r["AssA"], IDF1=r["IDF1"],
                                   IDSW=r["IDSW"], per=per)
        print(tag, row, r["HOTA"], flush=True)
json.dump(out, open("C:/dev/tune1280.json", "w"), indent=1)
print("TUNE1280", json.dumps(out))
