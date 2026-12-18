"""Compare COCO and MOT17 YOLO11s weights with the same stock ByteTrack."""
import argparse
import csv
import json
import shutil
from pathlib import Path

from run_b0 import ROOT, YOLO, evaluate, run_sequence
from run_b1 import digest


def without_sequence_04(sources, results):
    """Recompute combined TrackEval on the remaining sequences."""
    rows = []
    for label, source in sources:
        root = ROOT / "runs/c1_tracking/without_04" / label
        lengths = json.loads((source / "lengths.json").read_text())
        del lengths["MOT17-04-FRCNN"]
        for folder in ("gt", "trackers"):
            shutil.copytree(source / folder, root / folder, dirs_exist_ok=True)
        rows.extend(dict(detector=label, **row) for row in evaluate(root, lengths))
    with (results / "without_04.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "yolo11s.pt")
    parser.add_argument("--weights-source", default="",
                        help="Optional URL of the exact COCO checkpoint used")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    args.split = "test"
    baseline = ROOT / "runs/b0/test/all"
    run = ROOT / "runs/c1_tracking/coco"
    results = ROOT / "results/c1_tracking"
    for folder in (run / "trackers/B0/data", run / "videos", run / "detections", results):
        folder.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((baseline / "config.json").read_text())
    fine_tuned = ROOT / "runs/detect/mot17_yolo11s/weights/best.pt"
    if digest(fine_tuned) != cfg["weights_sha256"]:
        raise ValueError("Fine-tuned checkpoint does not match the existing run")
    expected = json.loads((baseline / "lengths.json").read_text())
    if len(expected) != 7 or sum(expected.values()) != 2659:
        raise ValueError("Expected the complete MOT17 test split")
    if {k: cfg[k] for k in ("imgsz", "conf", "iou", "classes", "max_det")} != {
        "imgsz": 640, "conf": .1, "iou": .7, "classes": [0], "max_det": 300,
    }:
        raise ValueError("run_sequence detector defaults differ from fine-tuned baseline")
    model = YOLO(str(args.weights))
    if model.names[0] != "person" or len(model.names) != 80:
        raise ValueError("Expected COCO YOLO11s weights with person at index zero")
    lengths = {}
    hashes = {}
    for name in expected:
        folder = ROOT / "data/raw/MOT17/train" / name
        lengths[name] = run_sequence(folder, run, model, cfg["tracker"], args)
        gt = Path("gt") / name / "gt/gt.txt"
        if lengths[name] != expected[name] or digest(run / gt) != digest(baseline / gt):
            raise ValueError(f"Ground truth mismatch: {name}")
        hashes[name] = {
            arm: digest(root / "detections" / (name + ".jsonl"))
            for arm, root in (("coco", run), ("mot17", baseline))
        }
    (run / "lengths.json").write_text(json.dumps(lengths, indent=2))
    evaluate(run, lengths)
    sources = (("coco", run), ("mot17", baseline))
    for label, source in sources:
        dest = results / label
        dest.mkdir(exist_ok=True)
        shutil.copyfile(source / "metrics.csv", dest / "metrics.csv")
        shutil.copytree(source / "evaluation/B0", dest / "trackeval", dirs_exist_ok=True)
    shutil.copytree(run / "trackers/B0/data", results / "coco/tracks", dirs_exist_ok=True)
    (results / "manifest.json").write_text(json.dumps({
        "settings": cfg, "lengths": lengths, "coco_weights_sha256": digest(args.weights),
        "coco_weights_source": args.weights_source,
        "detections_sha256": hashes,
    }, indent=2))
    with (run / "metrics.csv").open() as before, (baseline / "metrics.csv").open() as after, (
        results / "comparison.csv"
    ).open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["sequence", "frames", "metric", "coco_pretrained", "mot17_finetuned", "delta"])
        for a, b in zip(csv.DictReader(before), csv.DictReader(after), strict=True):
            if (a["sequence"], a["frames"]) != (b["sequence"], b["frames"]):
                raise ValueError("Evaluation rows misaligned")
            for key in ("HOTA", "IDF1", "MOTA", "IDSW", "CLR_TP", "CLR_FP", "CLR_FN", "Frag"):
                writer.writerow([a["sequence"], a["frames"], key, a[key], b[key],
                                 round(float(b[key]) - float(a[key]), 4)])
    without_sequence_04(sources, results)


if __name__ == "__main__":
    main()
