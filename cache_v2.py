"""v2 cache: one NPZ per sequence (boxes, vectors, offsets) plus manifest.json."""
import configparser
import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MOT17 = ROOT / "data/raw/MOT17/train"
MOT20 = ROOT / "data/raw/MOT20/train"
EXP_H_WEIGHTS = "5928ae237650794c48b2f3fcfb279032a22a7ccaaecd34f20f2652d09b9cd993"  # final YOLO11m


@dataclass
class SequenceData:
    name: str
    fps: int
    first: int
    boxes: list
    feats: list


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seq_fps(seq_dir):
    info = configparser.ConfigParser()
    info.read(Path(seq_dir) / "seqinfo.ini")
    return info["Sequence"].getint("frameRate")


def save_sequence(cache_dir, seq):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if len(seq.boxes) != len(seq.feats):
        raise ValueError(f"{seq.name}: boxes and features differ in length")
    for b, f in zip(seq.boxes, seq.feats):
        if b.shape != (len(b), 6) or f.shape != (len(b), 512):
            raise ValueError(f"{seq.name}: bad frame shapes {b.shape} {f.shape}")
    path = cache_dir / f"{seq.name}.npz"
    with path.open("wb") as stream:
        np.savez(stream,
                 boxes=np.concatenate(seq.boxes).astype(np.float32).reshape(-1, 6),
                 vectors=np.concatenate(seq.feats).astype(np.float32).reshape(-1, 512),
                 offsets=np.cumsum([0] + [len(b) for b in seq.boxes]))
    return digest(path)


def write_manifest(cache_dir, seqs, meta):
    cache_dir = Path(cache_dir)
    manifest = {
        "lengths": {n: len(s.boxes) for n, s in seqs.items()},
        "fps": {n: s.fps for n, s in seqs.items()},
        "first": {n: s.first for n, s in seqs.items()},
        "sha256": {n: digest(cache_dir / f"{n}.npz") for n in seqs},
        "meta": meta,
    }
    (cache_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


def load_split(cache_dir):
    cache_dir = Path(cache_dir)
    manifest = json.loads((cache_dir / "manifest.json").read_text())
    data = {}
    for name, n in manifest["lengths"].items():
        path = cache_dir / f"{name}.npz"
        if digest(path) != manifest["sha256"][name]:
            raise ValueError(f"Hash mismatch: {path}")
        with np.load(path, allow_pickle=False) as z:
            boxes, vectors, offsets = z["boxes"], z["vectors"], z["offsets"]
        if (offsets.shape != (n + 1,) or offsets[0] != 0 or offsets[-1] != len(boxes)
                or (np.diff(offsets) < 0).any() or boxes.shape != (len(boxes), 6)
                or vectors.shape != (len(boxes), 512)
                or not np.isfinite(boxes).all() or not np.isfinite(vectors).all()):
            raise ValueError(f"Invalid cache: {path}")
        cuts = list(zip(offsets[:-1], offsets[1:]))
        data[name] = SequenceData(name, manifest["fps"][name], manifest["first"][name],
                                  [boxes[a:b] for a, b in cuts], [vectors[a:b] for a, b in cuts])
    return data


def convert_old_mot17(split, out):
    """Convert runs/b0/{split}/all detections + runs/b1/{split}/all embeddings, hash-checked."""
    out = Path(out)
    base, reid = ROOT / "runs/b0" / split / "all", ROOT / "runs/b1" / split / "all"
    cfg = json.loads((ROOT / "results/association" / f"{split}_inputs.json").read_text())
    lengths = json.loads((base / "lengths.json").read_text())
    seqs = {}
    for name, n in lengths.items():
        raw = base / "detections" / f"{name}.jsonl"
        embs = reid / "embeddings" / f"{name}.npz"
        if digest(raw) != cfg["detections_sha256"][name] or digest(embs) != cfg["embeddings_sha256"][name]:
            raise ValueError(f"Old cache differs from the locked study: {name}")
        rows = [json.loads(line) for line in raw.read_text().splitlines()]
        boxes = [np.asarray(r["xyxy_conf_cls"], np.float32).reshape(-1, 6) for r in rows]
        with np.load(embs, allow_pickle=False) as z:
            vectors, offsets = z["vectors"], z["offsets"]
        if (len(rows) != n or [r["frame"] for r in rows] != list(range(rows[0]["frame"], rows[0]["frame"] + n))
                or not np.array_equal(np.diff(offsets), [len(b) for b in boxes])):
            raise ValueError(f"Misaligned old cache: {name}")
        feats = [vectors[a:b] for a, b in zip(offsets[:-1], offsets[1:])]
        seqs[name] = SequenceData(name, seq_fps(MOT17 / name), rows[0]["frame"], boxes, feats)
        save_sequence(out, seqs[name])
    write_manifest(out, seqs, {"source": f"old640 {split}", "weights_sha256": cfg["weights_sha256"],
                               "osnet_sha256": cfg["osnet_sha256"], "imgsz": 640})
    return out


def convert_old_mot20(out, cache=ROOT / "runs/mot20/cache"):
    """Concatenate the 100-frame MOT20 chunks into one v2 file per sequence, hash-checked."""
    from cache20 import LENGTHS
    out = Path(out)
    expected = json.loads((ROOT / "results/mot20/cache_sha256.json").read_text())
    seqs = {}
    for name, n in LENGTHS.items():
        boxes, feats = [], []
        for start in range(1, n + 1, 100):
            path = Path(cache) / f"{name}_{start:06}.npz"
            if digest(path) != expected[path.name]:
                raise ValueError(f"MOT20 chunk differs from the locked run: {path}")
            with np.load(path, allow_pickle=False) as z:
                det, vec, off = z["boxes"], z["vectors"], z["offsets"]
            if len(off) != min(100, n - start + 1) + 1 or off[-1] != len(det) or len(vec) != len(det):
                raise ValueError(path)
            boxes += [det[a:b].astype(np.float32) for a, b in zip(off[:-1], off[1:])]
            feats += [vec[a:b].astype(np.float32) for a, b in zip(off[:-1], off[1:])]
        seqs[name] = SequenceData(name, seq_fps(MOT20 / name), 1, boxes, feats)
        save_sequence(out, seqs[name])
    write_manifest(out, seqs, {"source": "old640 MOT20"})
    return out


def convert_exp_h(split, out, source=ROOT / "runs/exp_h", mot17=MOT17, names=None):
    """Convert the 1280 px caches of release exp-h-m1280-caches: same arrays, plus our manifest."""
    from prepare_mot17 import SEQUENCES, parse_seqinfo
    from run_b0 import bounds
    source, out = Path(source) / f"{split}_cache_m_1280", Path(out)
    ready = json.loads((source / "ready.json").read_text())
    if ready != {"weights_sha256": EXP_H_WEIGHTS, "imgsz": 1280}:
        raise ValueError(f"Unexpected detector in {source}: {ready}")
    seqs = {}
    for name in names or SEQUENCES:
        first, last = bounds(parse_seqinfo(Path(mot17) / name)[0], split)
        with np.load(source / f"{name}.npz", allow_pickle=False) as z:
            offsets = z["offsets"]
        if len(offsets) != last - first + 2:
            raise ValueError(f"{name}: {len(offsets) - 1} frames, expected {last - first + 1}")
        out.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / f"{name}.npz", out / f"{name}.npz")
        seqs[name] = SequenceData(name, seq_fps(Path(mot17) / name), first, range(last - first + 1), [])
    write_manifest(out, seqs, {"source": f"release exp-h-m1280-caches, {split}", **ready})
    return out
