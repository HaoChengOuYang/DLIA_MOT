"""Download CrowdHuman train zips from HuggingFace, convert fbox person labels, and build Stage 1/2 YAMLs."""
import json
import random
import subprocess
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/raw/crowdhuman"
CH_YOLO = ROOT / "data/crowdhuman_yolo"
MOT17_YOLO = ROOT / "data/mot17_yolo"
BASE_URL = "https://huggingface.co/datasets/sshao0516/CrowdHuman/resolve/main"
FILES = (
    "annotation_train.odgt",
    "CrowdHuman_train01.zip",
    "CrowdHuman_train02.zip",
    "CrowdHuman_train03.zip",
)


def convert_odgt_record(record, img_w, img_h):
    """Convert one CrowdHuman .odgt record into YOLO '0 xc yc w h' lines using non-ignored person fbox."""
    lines = []
    for box in record.get("gtboxes", ()):
        if box.get("tag") != "person":
            continue
        if box.get("extra", {}).get("ignore", 0) == 1:
            continue
        fbox = box.get("fbox")
        if not fbox or len(fbox) != 4:
            continue
        x, y, w, h = (float(v) for v in fbox)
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
        lines.append(f"0 {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
    return lines


def download_file(name):
    RAW.mkdir(parents=True, exist_ok=True)
    dest = RAW / name
    marker = RAW / f".{name}.done"
    if marker.exists() and dest.exists() and dest.stat().st_size > 0:
        print("skip download", name, flush=True)
        return dest
    url = f"{BASE_URL}/{name}"
    cmd = ["curl.exe", "-fL", "-C", "-", "--retry", "5", "--retry-delay", "5", "-o", str(dest), url]
    print("downloading", name, flush=True)
    subprocess.run(cmd, check=True)
    marker.write_text("ok", encoding="utf-8")
    return dest


def extract_zip(zip_path, img_dir):
    marker = RAW / f".{zip_path.name}.extracted"
    if marker.exists():
        print("skip extract", zip_path.name, flush=True)
        return
    img_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir() or not member.filename.lower().endswith(".jpg"):
                continue
            target = img_dir / Path(member.filename).name
            if not target.exists():
                with zf.open(member) as src, target.open("wb") as dst:
                    dst.write(src.read())
            count += 1
    marker.write_text(str(count), encoding="utf-8")
    print("extracted", zip_path.name, count, "images", flush=True)


def build_labels_and_yamls():
    img_dir = CH_YOLO / "images/train"
    lbl_dir = CH_YOLO / "labels/train"
    lbl_dir.mkdir(parents=True, exist_ok=True)
    odgt_path = RAW / "annotation_train.odgt"

    converted = 0
    total_boxes = 0
    with odgt_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            img_id = record["ID"]
            img_path = img_dir / f"{img_id}.jpg"
            if not img_path.exists():
                continue
            lbl_path = lbl_dir / f"{img_id}.txt"
            if not lbl_path.exists():
                with Image.open(img_path) as im:
                    w, h = im.size
                yolo_lines = convert_odgt_record(record, w, h)
                lbl_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
                total_boxes += len(yolo_lines)
            converted += 1
            if converted % 3000 == 0:
                print("converted labels:", converted, flush=True)

    if converted < 14900:
        raise ValueError(f"Expected >= 14,900 CrowdHuman train images, got {converted}")
    print(f"CrowdHuman train ready: {converted} images", flush=True)

    mot17_tune = (MOT17_YOLO / "images/tune").resolve().as_posix()
    stage1_yaml = CH_YOLO / "crowdhuman_stage1.yaml"
    stage1_yaml.write_text(
        f"train: {img_dir.resolve().as_posix()}\n"
        f"val: {mot17_tune}\n"
        "names:\n"
        "  0: person\n",
        encoding="utf-8",
    )

    mot17_train_imgs = sorted((MOT17_YOLO / "images/train").glob("*.jpg"))
    ch_train_imgs = sorted(img_dir.glob("*.jpg"))
    if not mot17_train_imgs:
        raise ValueError("Missing data/mot17_yolo/images/train; run prepare_mot17.py first")
    rng = random.Random(42)
    ch_sample = rng.sample(ch_train_imgs, k=min(len(mot17_train_imgs), len(ch_train_imgs)))
    mix_paths = [p.resolve().as_posix() for p in mot17_train_imgs + ch_sample]
    for p in mix_paths:
        if "/tune/" in p or "/test/" in p or "MOT20" in p:
            raise ValueError(f"Leakage check failed for path: {p}")

    mix_txt = CH_YOLO / "stage2_mix_train.txt"
    mix_txt.write_text("\n".join(mix_paths) + "\n", encoding="utf-8")

    stage2_yaml = CH_YOLO / "mot17_ch_mix_stage2.yaml"
    stage2_yaml.write_text(
        f"train: {mix_txt.resolve().as_posix()}\n"
        f"val: {mot17_tune}\n"
        "names:\n"
        "  0: person\n",
        encoding="utf-8",
    )
    print(f"Stage 2 mix ready: {len(mot17_train_imgs)} MOT17 + {len(ch_sample)} CrowdHuman = {len(mix_paths)} images", flush=True)


def main():
    for name in FILES:
        download_file(name)
    for name in FILES[1:]:
        extract_zip(RAW / name, CH_YOLO / "images/train")
    build_labels_and_yamls()


if __name__ == "__main__":
    main()
