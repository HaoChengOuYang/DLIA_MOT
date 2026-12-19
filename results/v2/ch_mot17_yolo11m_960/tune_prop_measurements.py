"""Tune-only measurements before redesigning PROP 1 / PROP 2 (11m cache, GT-matched detections, CMC on).

M1  Where is a lost person? Position error of four predictors at the frame the person is detected again.
M2  Who is the lost person? Plain EMA memory vs P2-protected memory: purity, frame-level confusion,
    and re-identification at reappearance against nearby people.
Writes nothing under results/; prints one JSON line.
"""
import json, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, "C:/dev/DLIA_MOT")
from ultralytics.engine.results import Boxes
from ultralytics.trackers.utils.kalman_filter import KalmanFilterXYAH
from cache_v2 import load_split
from calibrate import gt_matches, gt_rows
from cmc import warp_xyah
from motion import Motion
from run_p2 import POLICY, overlap_risk, update_policy
from replay_v2 import locks_for

TAG = "ch_mot17_yolo11m_960"
CACHE = f"C:/dev/DLIA_MOT/runs/v2/cache/{TAG}/tune"
CMC = "C:/dev/DLIA_MOT/runs/v2/cmc/MOT17/tune"
STATIC = ("MOT17-02", "MOT17-04", "MOT17-09")
locks = locks_for(TAG)
TH, TAU_R = locks["track_high"], locks["tau_refind"]
KF = KalmanFilterXYAH()
ALPHA, GAP = .1, 5


def xyah(b):
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, w / h, h])


def warp_pt(H, p):
    return H[:, :2] @ p + H[:, 2]


m1 = []          # one row per gap: name, length, state, errors per predictor (in GT heights)
m2_purity = defaultdict(list)    # (kind, after_overlap) -> cos(mem, own clean prototype)
m2_confuse = defaultdict(list)   # (kind, after_overlap) -> memory prefers another present person
m2_reid = defaultdict(list)      # kind -> (correct_vs_nearby, accepted_at_tau, d_own)
m2_counts = defaultdict(int)

for name, seq in load_split(CACHE).items():
    gt = gt_rows(name)
    matches = gt_matches(seq, gt)
    H = np.load(f"{CMC}/{name}.npz")["H"]
    n = len(seq.boxes)
    gtbox = []   # per local frame: {gid: (cx, cy, h)}
    for t in range(n):
        rows = gt.get(seq.first + t, np.zeros((0, 9)))
        rows = rows[(rows[:, 6] == 1) & (rows[:, 7] == 1)]
        gtbox.append({int(r[1]): np.array([r[2] + r[4] / 2, r[3] + r[5] / 2, r[5]]) for r in rows})
    risk = [overlap_risk(Boxes(b, (1, 1)), TH) for b in seq.boxes]

    # clean identity prototypes (diagnostic only; uses the whole tune split)
    proto = defaultdict(list)
    for t, mp in enumerate(matches):
        for j, g in mp.items():
            if seq.boxes[t][j, 4] >= TH and risk[t][j] < POLICY["moderate_iou"]:
                proto[g].append(seq.feats[t][j])
    proto = {g: (lambda v: v / np.linalg.norm(v))(np.mean(f, 0)) for g, f in proto.items() if len(f) >= 3}

    kf, motion, last, lastm, gapsim = {}, {}, {}, {}, {}
    mem = {"plain": {}, "prot": {}}
    last_overlap = {}
    for t in range(n):
        Ht = H[t]
        mp = matches[t]
        present = {g: j for j, g in mp.items()}
        # ---- M1: predict, then camera-warp, every identity that has started (as the tracker does) ----
        for g in list(kf):
            mean, cov = kf[g]
            if lastm.get(g) != t - 1:
                mean = mean.copy(); mean[7] = 0
            mean, cov = KF.predict(mean, cov)
            kf[g] = warp_xyah(mean, cov, Ht)
            motion[g].warp(Ht)
            last[g] = np.array([*warp_pt(Ht, last[g][:2]), last[g][2] * float(np.linalg.norm(Ht[:, 0]))])
            if g in gapsim:
                s = gapsim[g]
                s["vel"] = Ht[:, :2] @ s["vel"]
                s["pos"] = warp_pt(Ht, s["pos"]) + s["vel"]
        for g, j in present.items():
            z = xyah(seq.boxes[t][j])
            if g in gapsim and t - lastm[g] > 1:
                L = t - lastm[g] - 1
                truth = gtbox[t].get(g)
                if truth is not None:
                    s = gapsim.pop(g)
                    kfpos = kf[g][0][:2]
                    preds = {"kf": kfpos, "last": last[g][:2],
                             "state": s["pos"] if s["state"] not in ("warmup",) else kfpos,
                             "hold_if_stop": last[g][:2] if s["state"] == "stop" else kfpos}
                    m1.append(dict(seq=name, L=L, state=s["state"], static=name[:8] in STATIC,
                                   err={k: float(np.linalg.norm(p - truth[:2]) / truth[2]) for k, p in preds.items()}))
            gapsim.pop(g, None)
            if g not in kf:
                kf[g] = KF.initiate(z); motion[g] = Motion(seq.fps)
            else:
                kf[g] = KF.update(*kf[g], z)
            motion[g].observe(t, z[:2], z[3])
            last[g] = np.array([z[0], z[1], z[3]])
            lastm[g] = t
        # open a gap simulation for identities seen last frame and missing now
        for g in kf:
            if lastm[g] == t - 1 and g not in present and g not in gapsim:
                mo = motion[g]
                st = mo.state
                vel = getattr(mo, "velocity", np.zeros(2)) if st != "stop" else np.zeros(2)
                # last[g] already warped into frame t; take one step of velocity for frame t
                gapsim[g] = dict(state=st, vel=Ht[:, :2] @ vel if False else vel, pos=last[g][:2] + vel)
        # ---- M2: memories ----
        for g, j in present.items():
            if seq.boxes[t][j, 4] < TH:
                continue
            if risk[t][j] >= POLICY["moderate_iou"]:
                last_overlap[g] = t
            after = last_overlap.get(g, -99) >= t - 10
            f = seq.feats[t][j]
            for kind in ("plain", "prot"):
                m = mem[kind]
                if g in m:
                    if g in proto:
                        m2_purity[(kind, after)].append(float(m[g] @ proto[g]))
                    others = [1 - float(seq.feats[t][k] @ m[g]) for h, k in present.items() if h != g]
                    if others:
                        m2_confuse[(kind, after)].append(min(others) < 1 - float(f @ m[g]))
        # re-identification at reappearance (before this frame's update)
        for g, j in present.items():
            if seq.boxes[t][j, 4] < TH or g not in lastm or True is False:
                continue
        for g, j in present.items():
            if seq.boxes[t][j, 4] < TH:
                continue
            gap = t - mem.setdefault("_last", {}).get(g, t) - 1
            if gap >= GAP:
                box = xyah(seq.boxes[t][j])
                near = [k for h, k in present.items() if h != g and
                        np.linalg.norm(xyah(seq.boxes[t][k])[:2] - box[:2]) <= 2 * box[3]]
                for kind in ("plain", "prot", "dualmin", "plain_paired"):
                    if kind == "plain_paired":
                        if g not in mem["plain"] or g not in mem["prot"]:
                            continue
                        d = (lambda mg: (lambda x: 1 - float(x @ mg)))(mem["plain"][g])
                    elif kind == "dualmin":
                        if g not in mem["plain"] or g not in mem["prot"]:
                            continue
                        d = lambda x: min(1 - float(x @ mem["plain"][g]), 1 - float(x @ mem["prot"][g]))
                    else:
                        if g not in mem[kind]:
                            continue
                        d = (lambda mg: (lambda x: 1 - float(x @ mg)))(mem[kind][g])
                    own = d(seq.feats[t][j])
                    dist = [d(seq.feats[t][k]) for k in near]
                    m2_reid[kind].append((own < min(dist) if dist else True, own <= TAU_R, own, len(dist) > 0))
        for g, j in present.items():
            if seq.boxes[t][j, 4] < TH:
                continue
            f = seq.feats[t][j]
            for kind in ("plain", "prot"):
                m = mem[kind]
                rate = ALPHA if kind == "plain" else update_policy(risk[t][j], g in m, ALPHA, POLICY)[1]
                m2_counts[(kind, "skipped")] += rate == 0
                if g not in m:
                    if rate > 0:
                        m[g] = f
                elif rate > 0:
                    x = (1 - rate) * m[g] + rate * f
                    m[g] = x / max(np.linalg.norm(x), 1e-12)
            mem["_last"][g] = t


def summarize_m1(rows):
    out = {}
    for lo, hi in ((1, 5), (6, 15), (16, 30), (31, 60), (61, 10**6)):
        sel = [r for r in rows if lo <= r["L"] <= hi]
        if not sel:
            continue
        out[f"{lo}-{hi}"] = dict(n=len(sel), **{
            k: dict(median=round(float(np.median([r["err"][k] for r in sel])), 3),
                    within1=round(float(np.mean([r["err"][k] <= 1 for r in sel])), 3),
                    within2=round(float(np.mean([r["err"][k] <= 2 for r in sel])), 3))
            for k in ("kf", "last", "state", "hold_if_stop")})
    return out


res = dict(
    m1_all=summarize_m1(m1),
    m1_moving=summarize_m1([r for r in m1 if not r["static"]]),
    m1_by_state={s: summarize_m1([r for r in m1 if r["state"] == s and r["L"] >= 6]) for s in
                 ("warmup", "stop", "move", "accel", "decel", "turn")},
    m2_purity={f"{k}|after_overlap={a}": dict(n=len(v), mean=round(float(np.mean(v)), 4))
               for (k, a), v in sorted(m2_purity.items())},
    m2_confuse={f"{k}|after_overlap={a}": dict(n=len(v), rate=round(float(np.mean(v)), 4))
                for (k, a), v in sorted(m2_confuse.items())},
    m2_reid={k: dict(n=len(v), with_nearby=int(sum(x[3] for x in v)),
                     correct_vs_nearby=round(float(np.mean([x[0] for x in v if x[3]])), 4) if any(x[3] for x in v) else None,
                     accepted_at_tau=round(float(np.mean([x[1] for x in v])), 4),
                     median_d_own=round(float(np.median([x[2] for x in v])), 4)) for k, v in m2_reid.items()},
    m2_prot_skipped=int(m2_counts[("prot", "skipped")]),
)
print("MEASURE", json.dumps(res))
