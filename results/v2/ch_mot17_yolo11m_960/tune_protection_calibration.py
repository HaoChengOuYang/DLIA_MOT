"""Tune-only: same-ID next-frame distance when memory follows the P2 protection policy, and P2 rows re-run with that tau."""
import json, sys
from dataclasses import replace
import numpy as np
sys.path.insert(0, "C:/dev/DLIA_MOT")
from ultralytics.engine.results import Boxes
from cache_v2 import load_split
from calibrate import gt_matches, gt_rows
from run_p2 import POLICY, overlap_risk, update_policy
from replay_v2 import locks_for, run
from tracker_v2 import config_for

TAG = "ch_mot17_yolo11m_960"
CACHE = f"C:/dev/DLIA_MOT/runs/v2/cache/{TAG}/tune"
locks = locks_for(TAG)
th = locks["track_high"]
plain, prot = [], []
for name, seq in load_split(CACHE).items():
    matches = gt_matches(seq, gt_rows(name))
    mem = {"plain": {}, "prot": {}}; last = {}
    for t, (boxes, feats, mp) in enumerate(zip(seq.boxes, seq.feats, matches)):
        risk = overlap_risk(Boxes(boxes, (1, 1)), th)
        for j, g in mp.items():
            if boxes[j, 4] < th:
                continue  # the tracker only writes memory from high-score detections
            f = feats[j]
            for kind, out in (("plain", plain), ("prot", prot)):
                m = mem[kind]
                if g in m and last.get((kind, g)) == t - 1:
                    out.append(1 - float(f @ m[g]))
            for kind in ("plain", "prot"):
                m = mem[kind]
                rate = .1 if kind == "plain" else update_policy(risk[j], g in m, .1, POLICY)[1]
                if g not in m:
                    if rate > 0 or kind == "plain":
                        m[g] = f
                elif rate > 0:
                    x = (1 - rate) * m[g] + rate * f
                    m[g] = x / max(np.linalg.norm(x), 1e-12)
                if g in m:
                    last[(kind, g)] = t
plain, prot = np.array(plain), np.array(prot)
tp, tq = np.percentile(plain, 99), np.percentile(prot, 99)
print(f"PAIRS plain n={len(plain)} p99={tp:.4f} mean={plain.mean():.4f} | prot n={len(prot)} p99={tq:.4f} mean={prot.mean():.4f}")
print(f"share of protected same-ID pairs above the locked tau_veto {locks['tau_veto']:.4f}: {np.mean(prot > locks['tau_veto']):.4f} (plain {np.mean(plain > locks['tau_veto']):.4f})")
res = {}
for row in ("P2", "P2p", "P3p"):
    cfg = replace(config_for(row, locks), veto=float(tq))
    r = run(CACHE, row, cfg, f"C:/dev/DLIA_MOT/runs/v2/diag_tune/{row}_protcal", "tune",
            cmc_dir="C:/dev/DLIA_MOT/runs/v2/cmc/MOT17/tune")
    res[row] = {k: r[k] for k in ("HOTA", "AssA", "IDF1", "IDSW", "refinds")}
print("PROTCAL", json.dumps(res))
