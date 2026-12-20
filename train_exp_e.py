"""Experiment E: two-stage resumable YOLO11m training (CrowdHuman @ 640 -> MOT17+CH @ 960)."""
import argparse
import json
from pathlib import Path

import torch
from ultralytics import YOLO

from run_b1 import digest
from train_exp_b import completed_epochs

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs/detect"


def train_stage_oom_safe(name, init_weights, data_yaml, epochs, imgsz, batch_choices, extra_kwargs):
    stage_dir = RUNS / name
    done_file = stage_dir / "done.json"
    best_pt = stage_dir / "weights/best.pt"
    if done_file.exists() and best_pt.exists():
        print(f"[skip] {name} already completed: {best_pt}", flush=True)
        return best_pt

    last_pt = stage_dir / "weights/last.pt"
    done_ep = completed_epochs(stage_dir / "results.csv")
    if last_pt.exists() and 0 < done_ep < epochs:
        print(f"[resume] {name} from epoch {done_ep}/{epochs}", flush=True)
        try:
            results = YOLO(str(last_pt)).train(resume=True)
            batch_used = batch_choices[0]
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            torch.cuda.empty_cache()
            batch_used = batch_choices[-1]
            results = YOLO(str(last_pt)).train(resume=True, batch=batch_used, workers=2)
    else:
        results = None
        batch_used = batch_choices[0]
        for idx, b in enumerate(batch_choices):
            try:
                print(f"[start] {name} from {init_weights} epochs={epochs} imgsz={imgsz} batch={b}", flush=True)
                results = YOLO(str(init_weights)).train(
                    data=str(data_yaml),
                    epochs=epochs,
                    imgsz=imgsz,
                    batch=b,
                    nbs=64,
                    seed=42,
                    deterministic=True,
                    amp=True,
                    device=0 if torch.cuda.is_available() else "cpu",
                    workers=4 if idx == 0 else 2,
                    project=str(RUNS),
                    name=name,
                    exist_ok=True,
                    **extra_kwargs,
                )
                batch_used = b
                break
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower() or idx == len(batch_choices) - 1:
                    raise
                print(f"[oom] {name} batch={b} hit CUDA OOM, retrying smaller batch", flush=True)
                torch.cuda.empty_cache()

    if not best_pt.exists():
        raise FileNotFoundError(f"Expected best weights missing: {best_pt}")

    val_metrics = YOLO(str(best_pt)).val(
        data=str(data_yaml),
        split="val",
        imgsz=imgsz,
        batch=min(4, max(2, batch_used)),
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
        "batch": batch_used,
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
    parser.add_argument("stage", nargs="?", choices=("stage1", "stage2", "all"), default="all")
    args = parser.parse_args()

    ch_yaml = ROOT / "data/crowdhuman_yolo/crowdhuman_stage1.yaml"
    mix_yaml = ROOT / "data/crowdhuman_yolo/mot17_ch_mix_stage2.yaml"

    if args.stage in ("stage1", "all"):
        stage1_best = train_stage_oom_safe(
            name="ch_yolo11m_640",
            init_weights="yolo11m.pt",
            data_yaml=ch_yaml,
            epochs=15,
            imgsz=640,
            batch_choices=(8, 4),
            extra_kwargs={"cos_lr": True, "patience": 6, "close_mosaic": 3},
        )
    else:
        stage1_best = RUNS / "ch_yolo11m_640/weights/best.pt"

    if args.stage in ("stage2", "all"):
        train_stage_oom_safe(
            name="ch_mot17_yolo11m_960",
            init_weights=stage1_best,
            data_yaml=mix_yaml,
            epochs=20,
            imgsz=960,
            batch_choices=(2,),
            extra_kwargs={"lr0": 0.002, "lrf": 0.01, "cos_lr": True, "patience": 7, "close_mosaic": 5},
        )


if __name__ == "__main__":
    main()
