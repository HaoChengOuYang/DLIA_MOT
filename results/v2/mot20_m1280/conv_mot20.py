import json, shutil, sys
from pathlib import Path
sys.path.insert(0, "C:/dev/DLIA_MOT")
from cache_v2 import digest, load_split
ROOT = Path("C:/dev/DLIA_MOT")
SRC = Path("C:/dev/mot20_dl")
REF = ROOT / "runs/v2/cache/mot20_640/all"
DST = ROOT / "runs/v2/cache/mot20_m1280/all"
assert not DST.exists()
DST.mkdir(parents=True)
ref = json.loads((REF / "manifest.json").read_text())
ready = json.loads((SRC / "ready.json").read_text())
for n in ref["lengths"]:
    shutil.copyfile(SRC / f"{n}.npz", DST / f"{n}.npz")
meta = dict(source="junchengyou release exp-h-mot20-m1280-pt-caches", weights_sha256=ready["weights_sha256"],
            mode="global1280 pytorch .pt", options=dict(conf=0.1, iou=0.7, classes=[0], max_det=1000),
            encode_threshold=0.25, osnet="FastEncoder fp16 cuda-graph")
(DST / "manifest.json").write_text(json.dumps(dict(lengths=ref["lengths"], fps=ref["fps"], first=ref["first"],
    sha256={n: digest(DST / f"{n}.npz") for n in ref["lengths"]}, meta=meta), indent=2))
print({k: len(v.boxes) for k, v in load_split(DST).items()})
