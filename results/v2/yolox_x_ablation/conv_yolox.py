import json, shutil, sys
from pathlib import Path
sys.path.insert(0, "C:/dev/DLIA_MOT")
from cache_v2 import digest, load_split
ROOT = Path("C:/dev/DLIA_MOT")
SRC = Path("C:/dev/yolox_dl/x")
REF = ROOT / "runs/v2/cache/ch_mot17_yolo11m_1280/test"
DST = ROOT / "runs/v2/cache/yolox_x_ablation/test"
assert not DST.exists()
DST.mkdir(parents=True)
ref = json.loads((REF / "manifest.json").read_text())
src = json.loads((SRC / "manifest.json").read_text())
for n in ref["lengths"]:
    shutil.copyfile(SRC / f"{n}.npz", DST / f"{n}.npz")
meta = dict(source="HaoChengOuYang release yolox-x-ablation-mot17 (zip sha256 8b1d152c...)",
            weights="bytetrack_ablation.pth.tar", weights_sha256=src["weights"]["bytetrack_ablation.pth.tar"]["sha256"],
            mode="yolox_x_ablation test_size 800x1440 fp16 fused, boxes unclipped",
            options=dict(conf=0.1, nms=0.7, classes=[0]), encode_threshold=0.25,
            osnet="FastEncoder fp16 cuda-graph", osnet_sha256=src["weights"]["msmt17.pth"]["sha256"])
(DST / "manifest.json").write_text(json.dumps(dict(lengths=ref["lengths"], fps=ref["fps"], first=ref["first"],
    sha256={n: digest(DST / f"{n}.npz") for n in ref["lengths"]}, meta=meta), indent=2))
d = load_split(DST)
print({k: len(v.boxes) for k, v in d.items()})
