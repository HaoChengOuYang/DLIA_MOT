"""Line counts for the 1280 tracks (B0 and B1p_CMC_refind) with the locked lines and rule of configs/count_lines.json.

Reads existing test tracks only; no tracker is re-run and nothing is selected here.
Run from the repository root: python results/v2/ch_mot17_yolo11m_1280_counting/run_counting.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import eval_counting as e

e.METHODS = ["B0", "B1p_CMC_refind"]
TRACKS = ROOT / "results/v2/ch_mot17_yolo11m_1280"
e.TRACKS, e.OUT = TRACKS, Path(__file__).resolve().parent

config = json.loads((ROOT / "configs/count_lines.json").read_text())
sources = {n: e.load_sources(n, s["seqLength"]) for n, s in config["sequences"].items()}
counters = e.count_all(config, sources, config["rule"])
rows = e.count_rows(config, counters)
stats, events = e.match_all(config, counters)
summary = e.summarize(rows, stats)
for name, data in (("counts", rows), ("events", events), ("summary", summary), ("bootstrap", e.bootstrap(rows)),
                   ("directions", e.directions(config, sources)), ("causes", e.causes(config, sources, events))):
    e.write(e.OUT / f"{name}.csv", data)
