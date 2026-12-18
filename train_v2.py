"""Train the v2 YOLO11s detectors at 960 (run by the RTX 3080 Ti teammate).

  python train_v2.py --data mot17             # control: MOT17 0-40%, new labels
  python train_v2.py --data crowdhuman_mot17  # main: CrowdHuman + MOT17 0-40%, new labels
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
SETTINGS = dict(epochs=30, imgsz=960, batch=16, seed=42, deterministic=True, patience=10, cos_lr=True, workers=4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=["mot17", "crowdhuman_mot17"], required=True)
    parser.add_argument("--batch", type=int, default=SETTINGS["batch"], help="lower only if CUDA runs out of memory")
    args = parser.parse_args()
    yaml = ROOT / "data" / ("mot17_v2.yaml" if args.data == "mot17" else "crowdhuman_mot17.yaml")
    if not yaml.exists():
        raise FileNotFoundError(f"{yaml}: run prepare_v2.py first")
    name = f"v2_{args.data}_960"
    settings = dict(SETTINGS, batch=args.batch)
    YOLO("yolo11s.pt").train(data=str(yaml), device=0, project=str(ROOT / "runs/detect"), name=name,
                             exist_ok=True, **settings)
    best = ROOT / "runs/detect" / name / "weights/best.pt"
    out = ROOT / "results/v2/detector"
    out.mkdir(parents=True, exist_ok=True)
    record = dict(data=args.data, yaml=yaml.read_text(), settings=settings, gpu=torch.cuda.get_device_name(0),
                  weights=str(best.relative_to(ROOT)), weights_sha256=hashlib.sha256(best.read_bytes()).hexdigest(),
                  results_csv=(ROOT / "runs/detect" / name / "results.csv").read_text())
    (out / f"train_{args.data}.json").write_text(json.dumps(record, indent=2))
    print("DONE", record["weights"], record["weights_sha256"])


if __name__ == "__main__":
    main()
