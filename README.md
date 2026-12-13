# DLIA Final Project — Multi-Object Detection and Tracking (MOT17)

*Occlusion-Aware Appearance Association for Robust Multi-Pedestrian Tracking and Movement Analysis*

## Environment

- **GPU**: NVIDIA GeForce RTX 3080 Ti (12 GB)
- **Python**: 3.12 (`.venv`)
- **Frameworks**: PyTorch `2.14.1+cu126`, Ultralytics `8.4.236`

## Dataset & Split (`prepare_mot17.py`)

- **Dataset**: MOT17 (`train` sequences, `-FRCNN` version only to avoid 3x duplication across DPM/FRCNN/SDP)
- **Sequences (7)**: `MOT17-02`, `MOT17-04`, `MOT17-05`, `MOT17-09`, `MOT17-10`, `MOT17-11`, `MOT17-13` (5,316 frames total)
- **Split (half-val protocol + tuning split)**:
  - `train` (0–40%): 2,125 images, 45,794 person boxes
  - `tune` (40–50%): 532 images, 12,461 person boxes (used as YOLO validation split during training)
  - `test` (50–100%): 2,659 images, 54,039 person boxes (held-out val-half for final evaluation)

## C1 Controlled Comparison: Detector Fine-Tuning (`train_yolo11s.py`)

- **Model**: `yolo11s.pt`
- **Training Settings**: `imgsz=640`, `batch=16`, `epochs=30`, `patience=10`, `cos_lr=True`, `seed=42`, `deterministic=True`
- **Evaluation Split**: MOT17 `test` (50–100%, 2,659 images, 54,039 person instances), `classes=[0]` (`person`)

| Model | Precision | Recall | mAP50 | mAP50:95 |
|---|---:|---:|---:|---:|
| COCO-pretrained YOLO11s | 0.758 | 0.524 | 0.625 | 0.369 |
| MOT17 fine-tuned YOLO11s (`best.pt`) | **0.875** | **0.674** | **0.765** | **0.458** |

- Best weights: `runs/detect/mot17_yolo11s/weights/best.pt`
- Summary JSON: `runs/c1_detector_summary.json`

## Quick Start

```powershell
# 1. Prepare MOT17 dataset
.venv\Scripts\python.exe prepare_mot17.py

# 2. Run C1 evaluation & YOLO11s fine-tuning
.venv\Scripts\python.exe train_yolo11s.py
```
