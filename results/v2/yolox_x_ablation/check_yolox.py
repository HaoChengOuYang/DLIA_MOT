import json, sys
import numpy as np
from pathlib import Path
SRC = Path(sys.argv[1]); REF = Path(sys.argv[2])
man = json.loads((REF / "manifest.json").read_text())
def frames(z):
    b, o = z["boxes"], z["offsets"]
    return [b[o[i]:o[i+1]] for i in range(len(o)-1)]
def iou(a, b):
    x1 = np.maximum(a[:,None,0], b[None,:,0]); y1 = np.maximum(a[:,None,1], b[None,:,1])
    x2 = np.minimum(a[:,None,2], b[None,:,2]); y2 = np.minimum(a[:,None,3], b[None,:,3])
    inter = np.clip(x2-x1,0,None)*np.clip(y2-y1,0,None)
    ar = lambda t:(t[:,2]-t[:,0])*(t[:,3]-t[:,1])
    return inter/(ar(a)[:,None]+ar(b)[None,:]-inter+1e-9)
for n, L in man["lengths"].items():
    z = np.load(SRC / f"{n}.npz"); r = np.load(REF / f"{n}.npz")
    b, v, o = z["boxes"], z["vectors"], z["offsets"]
    assert b.shape[1] == 6 and v.shape == (len(b), 512) and o[0] == 0 and o[-1] == len(b), n
    assert len(o) - 1 == L, (n, len(o)-1, L)
    w, h = b[:,2]-b[:,0], b[:,3]-b[:,1]
    oob = ((b[:,0] < -50) | (b[:,1] < -50) | (b[:,2] > 1970) | (b[:,3] > 1130)).mean()
    big = (h > 1080).sum()
    F, R = frames(z), frames(r)
    res = {}
    for s in (-2, -1, 0, 1, 2):
        vals = []
        for i in range(L):
            j = i + s
            if not 0 <= j < L: continue
            a = F[i][F[i][:,4] >= 0.5]; c = R[j][R[j][:,4] >= 0.5]
            if len(a) and len(c): vals.append(iou(a[:,:4], c[:,:4]).max(1).mean())
        res[s] = round(float(np.mean(vals)), 3)
    print(f"{n} frames={L} boxes={len(b)} conf=[{b[:,4].min():.3f},{b[:,4].max():.3f}] cls={np.unique(b[:,5])} "
          f"w/h<=0:{int(((w<=0)|(h<=0)).sum())} oob={oob:.3f} h>1080:{big} hmax={h.max():.0f} "
          f"vec_nonzero={int((np.abs(v).sum(1)>0).sum())} shift_iou={res}")
