"""Train YOLO11s on MOT17 train split (0-40%) and run C1 evaluation on test split (50-100%)."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from ultralytics import YOLO


def evaluate_person_only(model: YOLO, data_yaml: Path, split: str, name: str, project: Path) -> dict[str, float]:
    """Evaluate detector on a split, restricting to COCO class 0 (person) for pretrained models."""
    metrics = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=640,
        batch=16,
        classes=[0],
        device=0 if torch.cuda.is_available() else "cpu",
        project=str(project),
        name=name,
        exist_ok=True,
        verbose=False,
    )
    return {
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
    }


def main() -> None:
    root = Path(__file__).resolve().parent
    data_yaml = root / "data" / "mot17_yolo" / "mot17.yaml"
    runs_dir = root / "runs" / "detect"
    runs_dir.mkdir(parents=True, exist_ok=True)

    print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Device : {torch.cuda.get_device_name(0)}")

    # 1. Baseline C1: COCO-pretrained YOLO11s (person class only) on test split (50-100%)
    print("\n[1/3] Evaluating COCO-pretrained YOLO11s on MOT17 test split (50-100%)...")
    coco_model = YOLO("yolo11s.pt")
    coco_metrics = evaluate_person_only(coco_model, data_yaml, "test", "c1_coco_yolo11s_test", runs_dir)
    print(f"COCO YOLO11s (test): {coco_metrics}")

    # 2. Fine-tune YOLO11s on MOT17 train split (0-40%), validating on tune split (40-50%)
    print("\n[2/3] Fine-tuning YOLO11s on MOT17 train split (0-40%)...")
    ft_model = YOLO("yolo11s.pt")
    ft_model.train(
        data=str(data_yaml),
        epochs=30,
        imgsz=640,
        batch=16,
        seed=42,
        deterministic=True,
        device=0 if torch.cuda.is_available() else "cpu",
        workers=4,
        project=str(runs_dir),
        name="mot17_yolo11s",
        exist_ok=True,
        patience=10,
        cos_lr=True,
    )

    # 3. Evaluate fine-tuned best.pt on test split (50-100%)
    best_weights = runs_dir / "mot17_yolo11s" / "weights" / "best.pt"
    print(f"\n[3/3] Evaluating fine-tuned YOLO11s ({best_weights}) on MOT17 test split (50-100%)...")
    best_model = YOLO(str(best_weights))
    ft_metrics = evaluate_person_only(best_model, data_yaml, "test", "c1_ft_yolo11s_test", runs_dir)
    print(f"Fine-tuned YOLO11s (test): {ft_metrics}")

    summary = {
        "seed": 42,
        "imgsz": 640,
        "epochs": 30,
        "batch": 16,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "c1_test_results": {
            "coco_pretrained_yolo11s": coco_metrics,
            "mot17_finetuned_yolo11s": ft_metrics,
        },
        "best_weights": str(best_weights),
    }
    summary_path = root / "runs" / "c1_detector_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved C1 summary to {summary_path}")


if __name__ == "__main__":
    main()
