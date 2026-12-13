"""Download MOT17 (if needed) and convert -FRCNN sequences to YOLO format.

Splits each of the 7 MOT17 training sequences by frame index:
  - 0-40%  : train (YOLO & ReID fine-tuning)
  - 40-50% : tune  (YOLO validation during training & tracker hyperparameter tuning)
  - 50-100%: test  (val-half, final evaluation only)
"""

from __future__ import annotations

import configparser
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

from tqdm import tqdm

MOT17_URL = "https://motchallenge.net/data/MOT17.zip"
SEQUENCES = [
    "MOT17-02-FRCNN",
    "MOT17-04-FRCNN",
    "MOT17-05-FRCNN",
    "MOT17-09-FRCNN",
    "MOT17-10-FRCNN",
    "MOT17-11-FRCNN",
    "MOT17-13-FRCNN",
]


class _DownloadProgress(tqdm):
    def update_to(self, blocks: int = 1, block_size: int = 1, total_size: int | None = None) -> None:
        if total_size is not None:
            self.total = total_size
        self.update(blocks * block_size - self.n)


def download_and_extract_mot17(raw_dir: Path) -> Path:
    """Download MOT17.zip and extract only train/*-FRCNN sequences if not present."""
    train_dir = raw_dir / "MOT17" / "train"
    if all((train_dir / seq / "gt" / "gt.txt").exists() for seq in SEQUENCES):
        print(f"[OK] MOT17 -FRCNN sequences already exist in {train_dir}")
        return train_dir

    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "MOT17.zip"

    if not zip_path.exists():
        print(f"Downloading MOT17 from {MOT17_URL} (~5.5 GB)...")
        with _DownloadProgress(unit="B", unit_scale=True, unit_divisor=1024, desc="MOT17.zip") as t:
            urllib.request.urlretrieve(MOT17_URL, zip_path, reporthook=t.update_to)

    print("Extracting MOT17/train/*-FRCNN sequences...")
    prefixes = tuple(f"MOT17/train/{seq}/" for seq in SEQUENCES)
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [m for m in zf.infolist() if m.filename.startswith(prefixes)]
        for member in tqdm(members, desc="Extracting"):
            zf.extract(member, raw_dir)

    return train_dir


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def parse_seqinfo(seq_dir: Path) -> tuple[int, int, int]:
    cfg = configparser.ConfigParser()
    cfg.read(seq_dir / "seqinfo.ini")
    seq = cfg["Sequence"]
    return int(seq["seqLength"]), int(seq["imWidth"]), int(seq["imHeight"])


def load_gt_boxes(gt_path: Path, img_w: int, img_h: int) -> dict[int, list[str]]:
    """Load MOT17 gt.txt into {frame_idx: [yolo_label_line, ...]}."""
    boxes_by_frame: dict[int, list[str]] = {}
    with gt_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 9:
                continue
            frame = int(parts[0])
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            conf_flag = int(float(parts[6]))
            cls_id = int(float(parts[7]))
            # MOT17: conf_flag == 1 and class == 1 (Pedestrian)
            if conf_flag != 1 or cls_id != 1:
                continue

            x1 = max(0.0, x)
            y1 = max(0.0, y)
            x2 = min(float(img_w), x + w)
            y2 = min(float(img_h), y + h)
            bw = x2 - x1
            bh = y2 - y1
            if bw <= 1.0 or bh <= 1.0:
                continue

            xc = (x1 + x2) / 2.0 / img_w
            yc = (y1 + y2) / 2.0 / img_h
            wn = bw / img_w
            hn = bh / img_h
            boxes_by_frame.setdefault(frame, []).append(f"0 {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
    return boxes_by_frame


def convert_to_yolo(train_dir: Path, out_dir: Path) -> Path:
    splits = ("train", "tune", "test")
    for split in splits:
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {s: 0 for s in splits}
    box_counts = {s: 0 for s in splits}

    for seq in SEQUENCES:
        seq_dir = train_dir / seq
        seq_len, img_w, img_h = parse_seqinfo(seq_dir)
        train_end = int(seq_len * 0.4)
        tune_end = int(seq_len * 0.5)
        gt_boxes = load_gt_boxes(seq_dir / "gt" / "gt.txt", img_w, img_h)

        for frame in tqdm(range(1, seq_len + 1), desc=seq):
            if frame <= train_end:
                split = "train"
            elif frame <= tune_end:
                split = "tune"
            else:
                split = "test"

            src_img = seq_dir / "img1" / f"{frame:06d}.jpg"
            if not src_img.exists():
                continue

            stem = f"{seq}_{frame:06d}"
            dst_img = out_dir / "images" / split / f"{stem}.jpg"
            dst_lbl = out_dir / "labels" / split / f"{stem}.txt"

            link_or_copy(src_img, dst_img)
            lines = gt_boxes.get(frame, [])
            dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

            counts[split] += 1
            box_counts[split] += len(lines)

    yaml_path = out_dir / "mot17.yaml"
    yaml_content = (
        f"path: {out_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/tune\n"
        "test: images/test\n"
        "names:\n"
        "  0: person\n"
    )
    yaml_path.write_text(yaml_content, encoding="utf-8")

    print("\n=== MOT17 YOLO Dataset Summary ===")
    for s in splits:
        print(f"  {s:5s}: {counts[s]:5d} images, {box_counts[s]:6d} person boxes")
    print(f"  YAML : {yaml_path}")
    return yaml_path


def main() -> None:
    root = Path(__file__).resolve().parent
    raw_dir = root / "data" / "raw"
    yolo_dir = root / "data" / "mot17_yolo"
    train_dir = download_and_extract_mot17(raw_dir)
    convert_to_yolo(train_dir, yolo_dir)


if __name__ == "__main__":
    main()
