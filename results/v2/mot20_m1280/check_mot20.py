import json, sys
import numpy as np
from pathlib import Path
SRC = Path(sys.argv[1]); REF = Path(sys.argv[2])
man = json.loads((REF / "manifest.json").read_text())
def iou(a, b):
    x1 = np.maximum(a[:,None,0], b[None,:,0]); y1 = np.maximum(a[:,None,1], b[None,:,1])
    x2 = np.minimum(a[:,None,2], b[None,:,2]); y2 = np.minimum(a[:,None,3], b[None,:,3])
    inter = np.clip(x2-x1,0,None)*np.clip(y2-y1,0,None)
    ar = lambda t:(t[:,2]-t[:,0])*(t[:,3]-t[:,1])
    return inter/(ar(a)[:,None]+ar(b)[None,:]-inter+1e-9)
for n, L in man["lengths"].items():
    z = np.load(SRC / f"{n}.npz"); r = np.load(REF / f"{n}.npz")
    b, v, o = z["boxes"], z["vectors"], z["offsets"]
    assert b.shape[1] == 6 and v.shape == (len(b), 512) and o[0] == 0 and o[-1] == len(b) and len(o) - 1 == L, n
    per = np.diff(o); ro = r["offsets"]; rb = r["boxes"]
    hi = b[:,4] >= .25; nz = np.abs(v).sum(1) > 0
    res = {}
    for s in (-2, -1, 0, 1, 2):
        vals = []
        for i in range(0, L, 10):
            j = i + s
            if not 0 <= j < L: continue
            a = b[o[i]:o[i+1]]; a = a[a[:,4] >= .5]; c = rb[ro[j]:ro[j+1]]; c = c[c[:,4] >= .5]
            if len(a) and len(c): vals.append(iou(a[:,:4], c[:,:4]).max(1).mean())
        res[s] = round(float(np.mean(vals)), 3)
    print(f"{n} frames={L} boxes={len(b)} max/frame={per.max()} frames_at_1000={(per>=1000).sum()} frames>300={(per>300).sum()} "
          f"conf=[{b[:,4].min():.3f},{b[:,4].max():.3f}] nan={bool(np.isnan(b).any() or np.isnan(v).any())} "
          f"vec_ok={bool((hi==nz).all())} shift_iou_vs_old640={res}")
