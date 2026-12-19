"""Two-stage resumable YOLO11s training: Stage 1 CrowdHuman @ 640, Stage 2 MOT17+CrowdHuman @ 960."""
import argparse
import csv
import json
from pathlib import Path

import torch
from ultralytics import YOLO

from run_b1 import digest

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs/detect"


def completed_epochs(results_csv):
    if not results_csv.exists():
        return 0
    with results_csv.open(newline="", encoding="utf-8") as stream:
        return sum(1 for _ in csv.DictReader(stream))


def train_stage(name, init_weights, data_yaml, epochs, imgsz, batch, extra_kwargs):
    stage_dir = RUNS / name
    done_file = stage_dir / "done.json"
    best_pt = stage_dir / "weights/best.pt"
    if done_file.exists() and best_pt.exists():
        print(f"[skip] {name} already completed: {best_pt}", flush=True)
        return best_pt

    last_pt = stage_dir / "weights/last.pt"
    done_ep = completed_epochs(stage_dir / "results.csv")
    if last_pt.exists() and 0 < done_ep < epochs:
        print(f"[resume] {name} from epoch {done_ep}/{epochs}: {last_pt}", flush=True)
        model = YOLO(str(last_pt))
        results = model.train(resume=True)
    else:
        print(f"[start] {name} from {init_weights} for {epochs} epochs @ imgsz={imgsz}, batch={batch}", flush=True)
        model = YOLO(str(init_weights))
        results = model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            nbs=64,
            seed=42,
            deterministic=True,
            amp=True,
            device=0 if torch.cuda.is_available() else "cpu",
            workers=4,
            project=str(RUNS),
            name=name,
            exist_ok=True,
            **extra_kwargs,
        )

    if not best_pt.exists():
        raise FileNotFoundError(f"Expected best weights missing: {best_pt}")

    val_metrics = YOLO(str(best_pt)).val(
        data=str(data_yaml),
        split="val",
        imgsz=imgsz,
        batch=min(8, max(2, batch)),
        classes=[0],
        device=0 if torch.cuda.is_available() else "cpu",
        project=str(RUNS),
        name=f"{name}_val_tune",
        exist_ok=True,
        verbose=False,
    )
    info = {
        "stage": name,
        "init_weights": str(init_weights),
        "data_yaml": str(data_yaml),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "best_pt": str(best_pt),
        "best_sha256": digest(best_pt),
        "tune_val": {
            "precision": float(val_metrics.box.mp),
            "recall": float(val_metrics.box.mr),
            "mAP50": float(val_metrics.box.map50),
            "mAP50_95": float(val_metrics.box.map),
        },
        "save_dir": str(getattr(results, "save_dir", stage_dir)),
    }
    done_file.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"[done] {name} tune_val={info['tune_val']} sha256={info['best_sha256'][:12]}", flush=True)
    return best_pt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("stage1", "stage2", "all"))
    parser.add_argument("--batch1", type=int, default=16)
    parser.add_argument("--batch2", type=int, default=4)
    args = parser.parse_args()

    ch_yaml = ROOT / "data/crowdhuman_yolo/crowdhuman_stage1.yaml"
    mix_yaml = ROOT / "data/crowdhuman_yolo/mot17_ch_mix_stage2.yaml"

    if args.stage in ("stage1", "all"):
        stage1_best = train_stage(
            name="ch_yolo11s_640",
            init_weights=ROOT / "yolo11s.pt",
            data_yaml=ch_yaml,
            epochs=15,
            imgsz=640,
            batch=args.batch1,
            extra_kwargs={"cos_lr": True, "patience": 6, "close_mosaic": 3},
        )
    else:
        stage1_best = RUNS / "ch_yolo11s_640/weights/best.pt"

    if args.stage in ("stage2", "all"):
        train_stage(
            name="ch_mot17_yolo11s_960",
            init_weights=stage1_best,
            data_yaml=mix_yaml,
            epochs=20,
            imgsz=960,
            batch=args.batch2,
            extra_kwargs={"lr0": 0.003, "lrf": 0.01, "cos_lr": True, "patience": 7, "close_mosaic": 5},
        )


if __name__ == "__main__":
    main()
