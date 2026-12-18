"""Fine-tune the OSNet appearance projection on MOT17 with a frozen backbone."""
import configparser
import json
from collections import defaultdict
from pathlib import Path

from optimize import write
from run_b0 import ROOT, SEQUENCES, cv2, np, torch
from run_b1 import Encoder, SHA, digest

OUT = ROOT / "results/c3"
DATA = ROOT / "data/raw/MOT17/train"
SEED = 42
EPOCHS = 8
TRAIN_BATCH = 64
ENCODE_BATCH = 32
MIN_VISIBILITY = .45


def crop(image, box):
    """Match the crop, resizing and RGB conversion used by the frozen encoder."""
    x, y, right, bottom = box
    h, w = image.shape[:2]
    patch = image[max(0, int(y)):min(h, int(np.ceil(bottom))),
                  max(0, int(x)):min(w, int(np.ceil(right)))]
    return cv2.resize(patch, (128, 256))[:, :, ::-1] if patch.size else None


@torch.inference_mode()
def pooled(encoder, crops):
    images = torch.from_numpy(np.stack(crops)).to(encoder.device).permute(0, 3, 1, 2).float()/255
    maps = encoder.model.featuremaps((images-encoder.mean)/encoder.std)
    return encoder.model.global_avgpool(maps).flatten(1)


def sample_tracks(name, split):
    seq = DATA / name
    info = configparser.ConfigParser()
    info.read(seq / "seqinfo.ini")
    n = info["Sequence"].getint("seqLength")
    train_end, tune_end = int(.4*n), n//2
    lo, hi, cap = (1, train_end, 12) if split == "train" else (train_end+1, tune_end, 8)
    by_id = defaultdict(list)
    for frame, tid, x, y, w, h, valid, klass, vis in np.loadtxt(seq/"gt/gt.txt", delimiter=","):
        if lo <= frame <= hi and valid == klass == 1 and vis >= MIN_VISIBILITY and w >= 8 and h >= 24:
            by_id[int(tid)].append((int(frame), (x,y,x+w,y+h)))
    for tid, samples in sorted(by_id.items()):
        spaced = []
        for frame, box in sorted(samples):
            if not spaced or frame-spaced[-1][0] >= 5:
                spaced.append((frame, box))
        if len(spaced) < 2:
            continue
        indices = np.linspace(0, len(spaced)-1, min(len(spaced),cap), dtype=int)
        for i in indices:
            frame, box = spaced[i]
            yield frame, tid, box


def collect(encoder, split):
    groups = []
    for name in SEQUENCES:
        frames = defaultdict(list)
        for frame, tid, box in sample_tracks(name, split):
            frames[frame].append((tid, box))
        crops, parts, labels, times = [], [], [], []
        for frame, entries in sorted(frames.items()):
            path = DATA / name / "img1" / f"{frame:06d}.jpg"
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(path)
            for tid, box in entries:
                person = crop(image, box)
                if person is None:
                    continue
                crops.append(person)
                labels.append(tid)
                times.append(frame)
                if len(crops) == ENCODE_BATCH:
                    parts.append(pooled(encoder, crops).cpu().numpy())
                    crops.clear()
        if crops:
            parts.append(pooled(encoder, crops).cpu().numpy())
        if not parts:
            raise ValueError(f"No eligible {split} crops for {name}")
        groups.append((name, torch.from_numpy(np.concatenate(parts)), np.array(labels), np.array(times)))
        print(split, name, len(labels), flush=True)
    return groups


@torch.no_grad()
def retrieval(projection, groups, device):
    ap, hits = [], []
    for _, vectors, ids, times in groups:
        z = torch.nn.functional.normalize(projection(vectors.to(device))).cpu().numpy()
        for i, scores in enumerate(z @ z.T):
            eligible = np.flatnonzero(np.abs(times-times[i]) >= 10)
            order = eligible[np.argsort(-scores[eligible], kind="stable")]
            correct = ids[order] == ids[i]
            positions = np.flatnonzero(correct)+1
            if len(positions):
                hits.append(float(correct[0]))
                ap.append(float(np.mean(np.arange(1,len(positions)+1)/positions)))
    if not ap:
        raise ValueError("No tune query has a nonadjacent positive")
    return dict(tune_mAP=float(np.mean(ap)), tune_rank1=float(np.mean(hits)), tune_queries=len(ap))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    cv2.setNumThreads(2)
    device = "cuda:0"
    encoder = Encoder(device)
    train, tune = [collect(encoder, split) for split in ("train", "tune")]
    projection = encoder.model.fc.eval()
    # Keep pretrained BatchNorm statistics. Only projection parameters receive gradients.
    vectors = torch.cat([part[1] for part in train])
    keys = [(part[0], int(tid)) for part in train for tid in part[2]]
    labels = {key: i for i, key in enumerate(sorted(set(keys)))}
    truth = torch.tensor([labels[key] for key in keys])
    classifier = torch.nn.Linear(512, len(labels), device=device)
    optimizer = torch.optim.AdamW([
        {"params": projection.parameters(), "lr": .0001},
        {"params": classifier.parameters(), "lr": .002},
    ], weight_decay=.0001)
    rows = [dict(epoch=0, train_loss="", train_id_accuracy="",
                 **retrieval(projection, tune, device))]
    best = None
    for epoch in range(1, EPOCHS+1):
        running_loss = correct = 0.
        for batch in torch.randperm(len(truth)).split(TRAIN_BATCH):
            target = truth[batch].to(device)
            logits = classifier(projection(vectors[batch].to(device)))
            loss = torch.nn.functional.cross_entropy(logits, target, label_smoothing=.1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()*len(batch)
            correct += (logits.argmax(1) == target).sum().item()
        row = dict(epoch=epoch, train_loss=running_loss/len(truth), train_id_accuracy=correct/len(truth),
                   **retrieval(projection, tune, device))
        rows.append(row)
        rank = (row["tune_mAP"], row["tune_rank1"])
        if best is None or rank > best[0]:
            best = rank, epoch
            torch.save({k: v.detach().cpu() for k,v in projection.state_dict().items()},
                       OUT / "osnet_fc_mot17.pt")
        print(row, flush=True)
        write(OUT / "training.csv", rows)
    checkpoint = OUT / "osnet_fc_mot17.pt"
    (OUT / "training_config.json").write_text(json.dumps({
        "initializer_sha256": SHA, "projection_sha256": digest(checkpoint), "seed": SEED,
        "epochs": EPOCHS, "selected_epoch": best[1], "batch": TRAIN_BATCH,
        "projection_lr": .0001, "classifier_lr": .002, "weight_decay": .0001,
        "label_smoothing": .1, "min_visibility": MIN_VISIBILITY, "min_crop_wh": [8,24],
        "min_sampling_gap_frames": 5, "max_crops_per_id": {"train":12,"tune":8},
        "train_crops": len(truth), "train_ids": len(labels),
        "tune_crops": sum(len(group[2]) for group in tune),
        "split": {"train":"1..floor(0.4*N)", "tune":"floor(0.4*N)+1..floor(0.5*N)"},
        "torch": torch.__version__, "device": torch.cuda.get_device_name(0),
    }, indent=2))


if __name__ == "__main__":
    main()
