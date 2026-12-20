"""REPORT.md §16 A: YOLOX-X on MOT17 test, A1 and A2, B0 and B1'+CMC+refind, each run once. Plus B0 at 1280."""
import json, sys
sys.path.insert(0, "C:/dev/DLIA_MOT")
from replay_v2 import final, locks_for, CACHE
base = locks_for("ch_mot17_yolo11m_960")
rows = ["B0", "B1p_CMC_refind"]
cache = CACHE / "yolox_x_ablation/test"
out = {}
out["A2"] = final(cache, "yolox_x_ablation/A2", rows, locks=dict(base), locks_from="ch_mot17_yolo11m_960")
out["A1"] = final(cache, "yolox_x_ablation/A1", rows, locks=dict(base, track_high=0.6, new_track=0.7),
                  locks_from="ch_mot17_yolo11m_960 with ByteTrack defaults 0.6/0.7")
out["B0_1280"] = final(CACHE / "ch_mot17_yolo11m_1280/test", "ch_mot17_yolo11m_1280", ["B0"],
                       locks_from="ch_mot17_yolo11m_960")
for k, v in out.items():
    for r in v:
        print(k, r["row"], {m: r.get(m) for m in ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW")})
