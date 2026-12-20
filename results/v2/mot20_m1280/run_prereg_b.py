"""REPORT.md §16 B: MOT20 with ch_mot17_yolo11m_960 @1280, B0 and B1'+CMC+refind, 11m MOT17-tune locks, each run once."""
import sys
sys.path.insert(0, "C:/dev/DLIA_MOT")
from replay_v2 import final, locks_for, CACHE
res = final(CACHE / "mot20_m1280/all", "mot20_m1280", ["B0", "B1p_CMC_refind"], locks=locks_for("ch_mot17_yolo11m_960"),
            cmc_dir=CACHE.parent / "cmc/MOT20/all", locks_from="ch_mot17_yolo11m_960")
for r in res:
    print("MOT20", r["row"], {m: r.get(m) for m in ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW")})
