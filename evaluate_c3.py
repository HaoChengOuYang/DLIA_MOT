"""Evaluate frozen and MOT17-adapted OSNet projections with locked P3."""
import csv
import configparser
import json
import shutil
from decimal import Decimal
from pathlib import Path

from matplotlib.figure import Figure
from optimize import Boxes, replay, write
from run_b1 import Encoder, digest
from train_c3 import DATA, OUT, ROOT, crop, cv2, np, pooled, torch

BASE = ROOT / "runs/b0/test/all"
FEATURES = ROOT / "runs/b1/test/all/embeddings"
WORK = ROOT / "runs/c3"


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def metadata():
    cfg = json.loads((ROOT / "results/association/test_inputs.json").read_text())
    lock = json.loads((ROOT / "results/association/locked.json").read_text())
    p3 = json.loads((ROOT / "results/p3/config.json").read_text())
    limits = json.loads((BASE / "lengths.json").read_text())
    if sum(limits.values()) != 2659 or len(limits) != 7 or lock["policy"] != "gated":
        raise ValueError("Unexpected P3 test protocol")
    for k in ("tracker", "alpha", "embeddings_sha256", "detections_sha256", "osnet_sha256"):
        if cfg[k] != p3[k]:
            raise ValueError(f"P3 provenance mismatch: {k}")
    for filename, key in (("motion.py", "motion_source_sha256"),
                          ("run_p2.py", "protection_source_sha256"),
                          ("run_p3.py", "combined_source_sha256")):
        if digest(ROOT / filename) != p3[key]:
            raise ValueError(f"P3 implementation mismatch: {filename}")
    return dict(cfg, protection=p3["protection"]), lock, limits


@torch.inference_mode()
def encode_sequence(encoder, adapted, name, n, cfg):
    path = BASE / "detections" / f"{name}.jsonl"
    features_path = FEATURES / f"{name}.npz"
    if digest(path) != cfg["detections_sha256"][name] or digest(features_path) != cfg["embeddings_sha256"][name]:
        raise ValueError(f"Frozen input checksum mismatch: {name}")
    records = [json.loads(line) for line in path.read_text().splitlines()]
    with np.load(features_path) as archive:
        original, offsets = archive["vectors"], archive["offsets"]
    seq = configparser.ConfigParser()
    seq.read(DATA / name / "seqinfo.ini")
    full_length = seq["Sequence"].getint("seqLength")
    source_frames = list(range(full_length//2+1, full_length+1))
    boxes = [Boxes(np.asarray(record["xyxy_conf_cls"], dtype=np.float32).reshape(-1,6), (1,1))
             for record in records]
    if ([record["frame"] for record in records] != source_frames or len(records) != n
            or len(offsets) != n+1 or not np.array_equal(np.diff(offsets), [len(x) for x in boxes])
            or offsets[0] != 0 or offsets[-1] != len(original)):
        raise ValueError(f"Detection alignment mismatch: {name}")
    updated = np.zeros_like(original)
    seen = np.zeros(len(original), dtype=bool)
    crops, indices = [], []
    minimum = 1.0

    def flush():
        nonlocal minimum
        emb = pooled(encoder, crops)
        frozen = torch.nn.functional.normalize(encoder.model.fc(emb)).cpu().numpy()
        candidate = torch.nn.functional.normalize(adapted(emb)).cpu().numpy()
        similarities = np.sum(frozen * original[indices], axis=1)
        if not np.isfinite(candidate).all() or not np.isfinite(similarities).all():
            raise ValueError(f"Nonfinite descriptor: {name}")
        minimum = min(minimum, float(similarities.min()))
        if minimum < .9999:
            raise ValueError(f"Frozen descriptor parity failed in {name}: {minimum}")
        updated[indices] = candidate
        seen[indices] = True
        crops.clear()
        indices.clear()

    for idx, (frame, frame_boxes) in enumerate(zip(source_frames, boxes, strict=True)):
        high = np.flatnonzero(frame_boxes.conf >= cfg["tracker"]["track_high_thresh"])
        if not len(high):
            continue
        source = DATA / name / "img1" / f"{frame:06d}.jpg"
        image = cv2.imread(str(source))
        if image is None:
            raise FileNotFoundError(source)
        for j in high:
            patch = crop(image, frame_boxes.xyxy[j])
            if patch is not None:
                crops.append(patch)
                indices.append(offsets[idx]+j)
        # Preserve the original encoder's one-frame batch shape and detection order.
        if crops:
            flush()
        if (idx+1) % 100 == 0:
            print("encode", name, idx+1, n, flush=True)
    if not np.array_equal(seen, np.any(original, axis=1)):
        raise ValueError(f"Descriptor availability changed: {name}")
    feature_cache = WORK / (name+".npz")
    np.savez(feature_cache, vectors=updated, offsets=offsets)
    segments = [(offsets[i], offsets[i+1]) for i in range(n)]
    return (list(zip(boxes, (original[a:b] for a,b in segments), strict=True)),
            list(zip(boxes, (updated[a:b] for a,b in segments), strict=True)),
            {"descriptors": int(seen.sum()), "min_frozen_cosine": minimum,
             "adapted_cache_sha256": digest(feature_cache)})


def curves():
    rows = read(OUT / "training.csv")
    selected = json.loads((OUT / "training_config.json").read_text())["selected_epoch"]
    fig = Figure(figsize=(10, 4), layout="constrained")
    loss, val = fig.subplots(1, 2)
    loss.plot([int(row["epoch"]) for row in rows[1:]],
              [float(row["train_loss"]) for row in rows[1:]], "o-", color="#ad5237")
    loss.set(xlabel="Epoch", ylabel="Cross-entropy", title="Training identity classification")
    for key, label in (("tune_mAP", "mAP"), ("tune_rank1", "Rank-1")):
        val.plot([int(row["epoch"]) for row in rows], [100*float(row[key]) for row in rows],
                 "o-", label=label)
    val.axvline(selected, linestyle="--", color="#677686", label="Selected epoch")
    val.set(xlabel="Epoch (0 = frozen OSNet)", ylabel="Retrieval score (%)",
            title="Tune split appearance retrieval")
    val.legend()
    for ax in (loss, val):
        ax.grid(alpha=.2)
    fig.savefig(OUT / "training_curves.png", dpi=150)


def main():
    from copy import deepcopy

    WORK.mkdir(parents=True, exist_ok=True)
    cfg, lock, lengths = metadata()
    settings = json.loads((OUT / "training_config.json").read_text())
    checkpoint = OUT / "osnet_fc_mot17.pt"
    if digest(checkpoint) != settings["projection_sha256"] or settings["initializer_sha256"] != cfg["osnet_sha256"]:
        raise ValueError("Wrong adapted checkpoint")
    cv2.setNumThreads(2)
    encoder = Encoder("cuda:0")
    adapted = deepcopy(encoder.model.fc)
    adapted.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    adapted.eval()
    original, updated, parity = {}, {}, {}
    for name, n in lengths.items():
        original[name], updated[name], parity[name] = encode_sequence(encoder, adapted, name, n, cfg)
        print("encoded", name, parity[name], flush=True)
    scores = []
    for arm, frames in (("frozen", original), ("mot17", updated)):
        work = WORK / arm
        scores.append({"encoder": arm, **replay((BASE,cfg,lengths,frames), "P3",
                                                lock["policy"],lock["weight"],work)})
        out = OUT / arm
        out.mkdir(exist_ok=True)
        shutil.copyfile(work/"metrics.csv", out/"metrics.csv")
        shutil.copytree(work/"evaluation/P3", out/"trackeval", dirs_exist_ok=True)
        if arm == "frozen":
            for name in lengths:
                src = ROOT / "results/association/P3/tracks" / (name+".txt")
                if src.read_text() != (work/"trackers/P3/data"/src.name).read_text():
                    raise ValueError(f"Frozen P3 row mismatch: {name}")
        else:
            shutil.copytree(work/"trackers/P3/data", out/"tracks", dirs_exist_ok=True)
    write(OUT / "test.csv", scores)
    changes = []
    for old, new in zip(read(OUT/"frozen/metrics.csv"), read(OUT/"mot17/metrics.csv"), strict=True):
        if (old["sequence"],old["frames"]) != (new["sequence"],new["frames"]):
            raise ValueError("TrackEval rows did not align")
        for key in ("HOTA","IDF1","MOTA","IDSW","CLR_FP","CLR_FN","Frag"):
            changes.append(dict(sequence=old["sequence"],frames=old["frames"],metric=key,
                                frozen=old[key],mot17=new[key],delta=Decimal(new[key])-Decimal(old[key])))
    write(OUT / "changes.csv", changes)
    (OUT / "test_manifest.json").write_text(json.dumps({
        "p3_settings": cfg, "association": {"policy":lock["policy"],"weight":lock["weight"]},
        "lengths": lengths, "encoder_projection_sha256": digest(checkpoint), "parity": parity,
    }, indent=2))
    curves()


if __name__ == "__main__":
    main()
