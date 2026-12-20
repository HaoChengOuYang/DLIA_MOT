import sys
import numpy as np
from pathlib import Path
SRC = Path(sys.argv[1]); GT = Path(sys.argv[2])
def iou(a, b):
    x1 = np.maximum(a[:,None,0], b[None,:,0]); y1 = np.maximum(a[:,None,1], b[None,:,1])
    x2 = np.minimum(a[:,None,2], b[None,:,2]); y2 = np.minimum(a[:,None,3], b[None,:,3])
    inter = np.clip(x2-x1,0,None)*np.clip(y2-y1,0,None)
    ar = lambda t:(t[:,2]-t[:,0])*(t[:,3]-t[:,1])
    return inter/(ar(a)[:,None]+ar(b)[None,:]-inter+1e-9)
for n in ("MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05"):
    g = np.loadtxt(GT / n / "gt/gt.txt", delimiter=",")
    g = g[(g[:,6] == 1) & (g[:,7] == 1) & (g[:,8] >= .25)]
    G = {}
    for r in g: G.setdefault(int(r[0]), []).append([r[2], r[3], r[2]+r[4], r[3]+r[5]])
    z = np.load(SRC / f"{n}.npz"); b, o = z["boxes"], z["offsets"]; L = len(o) - 1
    res = {}
    for s in (-2, -1, 0, 1, 2):
        vals = []
        for i in range(0, L, 10):
            f = i + 1 + s
            if f not in G: continue
            a = b[o[i]:o[i+1]]; a = a[a[:,4] >= .5]
            if len(a): vals.append((iou(a[:,:4], np.array(G[f])).max(1) >= .5).mean())
        res[s] = round(float(np.mean(vals)), 3)
    print(n, "precision@0.5 vs GT by shift", res, "max xy", b[:,2].max().round(0), b[:,3].max().round(0))
