# Tiled pedestrian detection vs full-image 1280

Both arms use Experiment E's CrowdHuman/MOT17-finetuned YOLO11m `best.pt` and eager FP16 inference on the RTX 4060 Laptop GPU. Held-out tracking uses the same P3 configuration with Experiment C's locked score and appearance weights, conditional OSNet features and Experiment D's sparse optical-flow camera compensation. Camera transforms are recalculated with the same algorithm and settings in both arms because the foreground masks depend on each arm's detections. Recovery and interpolation experiments are excluded from both arms.

Tune evaluates 2×2 and 3×2 grids with 15% and 25% overlap on the 532 MOT17 tune frames. The physical tile size is derived from the image dimensions, grid shape and overlap. For both grid sizes, all tiles from one frame are batched at an input size of 768. Tile detections are translated back to image coordinates, boxes clipped within four pixels of an interior seam are suppressed, and the repository's existing IoU 0.55 NMS merges detections. Exterior image boundaries are exempt from seam suppression. Both arms retain the same final 300-detection cap per frame.

Small pedestrians have GT boxes under 64 pixels tall in the original image. Detection Recall counts a small GT box as recovered when it receives a one-to-one match at IoU ≥ 0.50 from a detection scoring at least 0.45. Matching includes all valid pedestrian GT before selecting the small-box subset. Tune ranks grid and overlap by small-person Recall, then pedestrian precision, then detector FPS. No held-out labels enter the selection.

| MOT17 tune mode | Small matched / GT | Small Recall | Detector precision | Detector FPS |
| --- | ---: | ---: | ---: | ---: |
| Full 1280 | 598 / 1,144 | 52.27% | 92.35% | 36.36 |
| 2×2, 15% | 576 / 1,144 | 50.35% | 91.24% | 26.59 |
| **2×2, 25%** | **609 / 1,144** | **53.23%** | 89.99% | 29.50 |
| 3×2, 15% | 478 / 1,144 | 41.78% | 90.66% | 16.22 |
| 3×2, 25% | 571 / 1,144 | 49.91% | 89.33% | 17.24 |

Held-out scores use all 2,659 MOT17 test frames and all 8,931 labeled MOT20 frames. Pipeline FPS is measured from JPEG reading through YOLO, tile merge when applicable, conditional OSNet, camera compensation and P3 update. Output writing, GT matching and TrackEval are outside the timed interval. Timing excludes the first 20 frames of each sequence, which still contribute to quality metrics. GPU memory is PyTorch peak allocated and reserved memory after this warmup, with the sequence maximum reported at dataset level. Tune is detector-only. Full-image and tiled held-out measurements include the tracker.

## Held-out results

| Split | Mode | Small Recall | HOTA | IDF1 | MOTA | IDSW | Pipeline FPS | Peak allocated / reserved MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MOT17 test | Full 1280 | 38.99% | 60.6228 | 72.9112 | 63.3008 | 150 | 21.03 | 333.2 / 726 |
| MOT17 test | 2×2, 25% | 37.30% | 52.0551 | 61.6935 | 44.7504 | 153 | 18.20 | 482.1 / 926 |
| MOT20 | Full 1280 | 34.57% | 50.1575 | 64.1964 | 69.4763 | 3,387 | 7.85 | 525.2 / 918 |
| MOT20 | 2×2, 25% | 29.75% | 47.4438 | 61.7541 | 66.8851 | 3,485 | 6.88 | 683.2 / 1,196 |

On MOT17 test, the selected grid recovered 1,520 of 4,075 small GT boxes versus 1,589 for full-image inference. For boxes at least 64 pixels tall, detector Recall dropped from 75.54% to 54.69%. The regression in tracking coincides with a broad decline in detector Recall, including 10,721 additional TrackEval misses. P95 pipeline latency went from 65.67 to 77.49 ms.

On MOT20, the selected grid recovered 15,838 of 53,234 small GT boxes versus 18,405 for full-image inference. HOTA dropped by 2.7137 points, with 26,843 more TrackEval misses and 98 more ID switches. P95 pipeline latency went from 209.11 to 239.90 ms. Detector throughput alone dropped from 38.43 to 22.85 FPS before OSNet and P3 costs.

Retain full-image 1280 for the tested checkpoint and P3 pipeline. The tune gain of 0.96 percentage points in small-box Recall did not transfer to either held-out split. The comparison covers pure tiled inference and one eager FP16 run per mode on the same GPU. Full-frame plus tiled fusion and other backend runtimes were outside this evaluation.

Three tests verify coverage, tile translation and duplicate suppression, and the small-person Recall rule. The tune lock, complete split counts, timing denominators, per-sequence detection totals and runner source hash were checked against the output tables.

## Reproduce

On CUDA with the local Experiment E checkpoint and both datasets available, run `python eval_tiles.py`. The script writes the tune choice before running held-out evaluation and keeps completed sequence checkpoints under `runs/tiles` so an interrupted run can resume. The [tune results](tune.csv), [locked settings](locked.json), [Recall and performance results](recall_performance.csv) and [TrackEval scores](trackeval.csv) are published here.
