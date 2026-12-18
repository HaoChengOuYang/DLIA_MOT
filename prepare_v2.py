"""v2 detector data: MOT17 with person-like classes 1/2/7 as positives, and CrowdHuman full-body boxes.

Usage:
  python prepare_v2.py mot17        # data/mot17_yolo_v2 (same 40/10/50 frame split)
  python prepare_v2.py crowdhuman   # data/crowdhuman_yolo from data/raw/CrowdHuman
Both commands (re)write the dataset YAMLs.
"""
import argparse
import json
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from prepare_mot17 import SEQUENCES, link_or_copy, parse_seqinfo

ROOT = Path(__file__).resolve().parent
POSITIVE_CLASSES = {1, 2, 7}  # pedestrian, person on vehicle, static person


def yolo_line(x, y, w, h, img_w, img_h):
    """Clip a tlwh box to the image; return a YOLO line or None when <= 1 px remains."""
    x1, y1 = max(0., x), max(0., y)
    x2, y2 = min(float(img_w), x + w), min(float(img_h), y + h)
    bw, bh = x2 - x1, y2 - y1
    if bw <= 1. or bh <= 1.:
        return None
    return f"0 {(x1+x2)/2/img_w:.6f} {(y1+y2)/2/img_h:.6f} {bw/img_w:.6f} {bh/img_h:.6f}"


def load_gt_boxes_v2(gt_path, img_w, img_h):
    boxes = {}
    for line in Path(gt_path).read_text().splitlines():
        parts = line.strip().split(",")
        if len(parts) < 9 or int(float(parts[7])) not in POSITIVE_CLASSES:
            continue
        row = yolo_line(*map(float, parts[2:6]), img_w, img_h)
        if row:
            boxes.setdefault(int(parts[0]), []).append(row)
    return boxes


def convert_mot17_v2(train_dir, out_dir):
    counts = {}
    for split in ("train", "tune", "test"):
        for kind in ("images", "labels"):
            (out_dir / kind / split).mkdir(parents=True, exist_ok=True)
    for seq in SEQUENCES:
        n, w, h = parse_seqinfo(train_dir / seq)
        gt = load_gt_boxes_v2(train_dir / seq / "gt/gt.txt", w, h)
        for frame in tqdm(range(1, n + 1), desc=seq):
            split = "train" if frame <= int(n * .4) else "tune" if frame <= int(n * .5) else "test"
            stem = f"{seq}_{frame:06d}"
            link_or_copy(train_dir / seq / "img1" / f"{frame:06d}.jpg", out_dir / "images" / split / f"{stem}.jpg")
            lines = gt.get(frame, [])
            (out_dir / "labels" / split / f"{stem}.txt").write_text("".join(x + "\n" for x in lines))
            images, labels = counts.get(split, (0, 0))
            counts[split] = (images + 1, labels + len(lines))
    print(json.dumps(counts))
    return counts


def crowdhuman_lines(record, img_w, img_h):
    lines = []
    for box in record["gtboxes"]:
        if box.get("tag") != "person" or box.get("extra", {}).get("ignore", 0) == 1:
            continue
        row = yolo_line(*map(float, box["fbox"]), img_w, img_h)
        if row:
            lines.append(row)
    return lines


def convert_crowdhuman(odgt, images, out_dir):
    (out_dir / "images/train").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels/train").mkdir(parents=True, exist_ok=True)
    count = 0
    for line in tqdm(Path(odgt).read_text().splitlines(), desc="CrowdHuman"):
        record = json.loads(line)
        source = Path(images) / f"{record['ID']}.jpg"
        with Image.open(source) as image:
            w, h = image.size
        link_or_copy(source, out_dir / "images/train" / source.name)
        (out_dir / "labels/train" / f"{record['ID']}.txt").write_text(
            "".join(x + "\n" for x in crowdhuman_lines(record, w, h)))
        count += 1
    print("CrowdHuman images", count)
    return count


def write_yamls(root):
    mot = (root / "data/mot17_yolo_v2").as_posix()
    crowd = (root / "data/crowdhuman_yolo/images/train").as_posix()
    paths = {"mot17": root / "data/mot17_v2.yaml", "crowdhuman_mot17": root / "data/crowdhuman_mot17.yaml"}
    tail = f"val: {mot}/images/tune\ntest: {mot}/images/test\nnames:\n  0: person\n"
    paths["mot17"].write_text(f"train: {mot}/images/train\n" + tail)
    paths["crowdhuman_mot17"].write_text(f"train:\n  - {crowd}\n  - {mot}/images/train\n" + tail)
    return paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["mot17", "crowdhuman"])
    args = parser.parse_args()
    if args.dataset == "mot17":
        convert_mot17_v2(ROOT / "data/raw/MOT17/train", ROOT / "data/mot17_yolo_v2")
    else:
        raw = ROOT / "data/raw/CrowdHuman"
        convert_crowdhuman(raw / "annotation_train.odgt", raw / "Images", ROOT / "data/crowdhuman_yolo")
    print(write_yamls(ROOT))


if __name__ == "__main__":
    main()
