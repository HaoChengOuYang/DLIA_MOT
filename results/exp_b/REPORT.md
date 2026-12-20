# Experiment B & A+B: CrowdHuman Pretraining + MOT17 `imgsz=960` Retraining

**Retraining `YOLO11s` with CrowdHuman (15,000 images) → 1:1 MOT17 `0–40%` + CrowdHuman at `imgsz=960` and pairing it with Experiment A's accelerated OSNet raises MOT17 HOTA from 45.96 to 56.26–56.53 (+10.3–10.6), MOT20 HOTA from 17.80 to 51.51–51.73 (+33.7–33.9), and MOT20 MOTA from 16.86 to 72.38–72.76 (+55.5–55.9), while running at 26.16 FPS (`global960 + P3_fastcond`).**

## Training protocol & zero-leakage verification

- **Stage 1 (`ch_yolo11s_640`)**: `yolo11s.pt` → 15 epochs on 15,000 CrowdHuman `train` images (`fbox`, non-ignored `person` only) at `imgsz=640`, `batch=16`, `nbs=64`, `cos_lr=True`. Validated only on MOT17 `tune` (532 frames): `P=0.8563, R=0.6642, mAP50=0.7630, mAP50-95=0.4305`.
  - `best.pt` SHA-256: `bf4ef063bd0032d1183cdd54fac86314c6cdb0b9bf02ad45e1654506be3f789e`
- **Stage 2 (`ch_mot17_yolo11s_960`)**: Stage 1 `best.pt` → 20 epochs on 4,250 images (2,125 MOT17 `0–40%` `train` + 2,125 deterministic `seed=42` CrowdHuman `train` sample) at `imgsz=960`, `batch=4`, `nbs=64`, `lr0=0.003`, `cos_lr=True`. Validated only on MOT17 `tune` (532 frames): `P=0.9175, R=0.8189, mAP50=0.9025, mAP50-95=0.6135`.
  - `best.pt` SHA-256: `12aaf4c2aaeda3a6c330da03bb400e10bd27de4265e2d6bc51363273e9aaa467`
- **Leakage check**: Zero MOT17 `tune`/`test` or MOT20 frames entered training; MOT17 `test` (2,659) and MOT20 (8,931) were evaluated strictly with prior locked tracker parameters (`results/association/locked.json` and `results/fast_reid/locked.json`).

## Full MOT17 (2,659 frames) and MOT20 (8,931 frames) results

| Detector | Mode | Tracker | MOT17 HOTA | MOT17 IDF1 | MOT17 MOTA | MOT17 IDSW | MOT20 HOTA | MOT20 IDF1 | MOT20 MOTA | MOT20 IDSW |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Old (`mot17_yolo11s`) | `global640` | B0 (Origin) | 45.9613 | 53.5181 | 40.5129 | 697 | 17.8034 | 22.2570 | 16.8637 | 4625 |
| Old (`mot17_yolo11s`) | `global960` | P3 (PR #2) | 49.0708 | 57.8637 | 45.4424 | 548 | 20.4717 | 25.9476 | 19.7695 | 5202 |
| Old (`mot17_yolo11s`) | `multiscale` | P3 (PR #2) | 49.2459 | 58.0233 | 43.7919 | 576 | 21.7115 | 27.8458 | 21.7322 | 5598 |
| Old (`mot17_yolo11s`) | `global960` | `P3_fastcond` (Exp A) | 49.0633 | 57.7439 | 45.4406 | 551 | 20.4442 | 25.9159 | 19.7627 | 5196 |
| Old (`mot17_yolo11s`) | `multiscale` | `P3_fastcond` (Exp A) | 49.2385 | 58.0118 | 43.7771 | 575 | 21.7131 | 27.8478 | 21.7231 | 5600 |
| **New (`ch_mot17_960`)** | `global640` | B0 | 52.7885 | 61.9042 | 51.6321 | 667 | 47.0356 | 57.4634 | 68.9229 | 6810 |
| **New (`ch_mot17_960`)** | `global640` | `P3_fastcond` | 53.1540 | 62.9183 | 51.7986 | 614 | 48.1746 | 59.9214 | 68.9571 | 6257 |
| **New (`ch_mot17_960`)** | `global960` | B0 | **56.5273** | 66.1838 | 57.8920 | 413 | 50.6982 | 63.2463 | 72.3816 | 5040 |
| **New (`ch_mot17_960`)** | `global960` | `P3_fp16graph` | 56.1792 | 66.1055 | 58.2843 | 389 | 51.5058 | 64.9060 | 72.3732 | 4706 |
| **New (`ch_mot17_960`)** | `global960` | `P3_fastcond` | 56.2597 | 66.2419 | **58.2935** | **386** | 51.5065 | 64.9027 | 72.3762 | **4706** |
| **New (`ch_mot17_960`)** | `multiscale` | B0 | 55.6102 | 65.4793 | 56.0823 | 463 | 51.2508 | 63.9129 | 72.7603 | 5109 |
| **New (`ch_mot17_960`)** | `multiscale` | `P3_fastcond` | 56.4311 | **67.0086** | 56.1064 | 425 | **51.7300** | **65.0283** | **72.7625** | 4836 |

## Matched MOT17 FPS & peak VRAM (RTX 4060 Laptop, 3 repeats × 240 frames = 720 frames/arm)

*(Note: during this run the laptop was running on higher GPU clock/power headroom than the earlier throttled baseline run, so compare stage ratios alongside raw FPS.)*

| Mode | Variant | FPS | Repeat range | Mean ms | P95 ms | Decode ms | YOLO+NMS ms | OSNet ms | Tracking ms | Skip % | Peak Alloc / Res MiB |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| `global960` | B0 | **42.343** | 40.312–43.864 | 23.616 | 35.566 | 4.403 | 16.955 | 0.000 | 2.259 | 0.0% | **141.3 / 206.0** |
| `global960` | `P3_fastcond` | 26.160 | 25.756–26.697 | 38.227 | 52.240 | 4.211 | 16.466 | 11.651 | 5.899 | 28.72% | 283.1 / 612.0 |
| `multiscale` | B0 | 24.611 | 24.503–24.801 | 40.632 | 58.231 | 4.238 | 34.114 | 0.000 | 2.281 | 0.0% | 141.2 / 216.0 |
| `multiscale` | `P3_fastcond` | 17.525 | 17.358–17.610 | 57.062 | 80.625 | 4.231 | 34.854 | 11.843 | 6.135 | 27.21% | 283.0 / 622.0 |

## Recommendation

**Use single-pass `global960 + P3_fastcond` (26.16 FPS, 52.2 ms P95, 283 MiB allocated).** It beats the old `multiscale P3` baseline by **+7.01 MOT17 HOTA**, **+14.50 MOT17 MOTA**, **−190 IDSW**, and **+29.80 MOT20 HOTA / +50.64 MOT20 MOTA**, and beats the new `multiscale` on MOT17 MOTA (+2.19) and IDSW on both MOT17 (−39) and MOT20 (−130) while running **49.3% faster** (26.16 vs 17.53 FPS).

See [MOT17 metrics](MOT17/sequence_metrics.csv), [MOT20 metrics](MOT20/sequence_metrics.csv), and [performance summary](performance/summary.csv).
