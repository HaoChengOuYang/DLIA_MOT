# Full-image 1280 with small-person tile supplementation

The fusion arm starts with all full-image 1280 detections and preserves their coordinates, scores and ordering. It reuses the prior 2×2, 25%-overlap grid at tile input size 768, including its seam handling and tile-to-tile NMS. Only tile boxes with positive dimensions, height under 64 original-image pixels, and confidence meeting the tune cutoff qualify. A tile box is rejected if its IoU with any full-image box reaches the duplicate cutoff or if any full-image box covers at least 80% of its area. Tile boxes are added in descending score order until the shared 300-box limit is reached. Frames with 300 full-image boxes skip tile inference. No GT is used by the fusion rule.

Both arms use the same Experiment E YOLO11m weights, FP16 inference, OSNet weights and Experiment C/D P3 configuration. Camera compensation runs with identical settings, using the corresponding arm's detections for the foreground mask. The prior full-image baseline from commit `3eddf28` provides the held-out TrackEval and performance rows. It uses the same frames, checkpoint, GPU, measurement scope and warmup as the fusion experiment. The full-image detector was run again on MOT17 tune and reproduced all of its original aggregate detection counts.

## Tune selection

On the 532-frame MOT17 tune split, the nine candidates combine tile score cutoffs of 0.45, 0.55 and 0.65 with duplicate IoU cutoffs of 0.20, 0.35 and 0.50. The selection prioritizes small-person Recall, then overall detector precision, then the higher score cutoff and lower duplicate IoU cutoff. Both held-out splits use the locked score ≥0.45 and duplicate IoU ≥0.50.

| Tile score cutoff | IoU 0.20 | IoU 0.35 | IoU 0.50 |
| --- | ---: | ---: | ---: |
| 0.45 | 602 / 1,144 | 603 / 1,144 | **605 / 1,144** |
| 0.55 | 599 / 1,144 | 600 / 1,144 | 602 / 1,144 |
| 0.65 | 598 / 1,144 | 598 / 1,144 | 598 / 1,144 |

Recall uses one-to-one matches at IoU ≥0.50 with detections scoring ≥0.45. Full-image tune Recall was 598/1,144 (52.27%), and the selected gate reached 605/1,144 (52.88%). The selected gate added 26 detections at the evaluation threshold and gained seven net GT matches. Overall detector precision changed from 92.35% to 92.19%.

## Measurements

TrackEval uses all 2,659 MOT17 test frames and all 8,931 labeled MOT20 frames. FPS measures JPEG read through YOLO, fusion, OSNet, camera compensation and the P3 update. Output writing, GT matching and TrackEval are excluded. The first 20 frames of each sequence warm up timed operations and still count for quality. Peak memory is PyTorch allocated and reserved memory after warmup. The two modes' performance figures were recorded in separate complete passes.

| Split | Mode | Small matched / GT | Small Recall | HOTA | IDF1 | MOTA | IDSW | Pipeline FPS | Peak allocated / reserved MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MOT17 test | Full 1280 | 1,589 / 4,075 | 38.99% | 60.6228 | 72.9112 | 63.3008 | 150 | 21.03 | 333.2 / 726 |
| MOT17 test | Fusion | 1,603 / 4,075 | 39.34% | 60.5525 | 72.7255 | 63.2675 | 152 | 12.42 | 385.7 / 844 |
| MOT20 | Full 1280 | 18,405 / 53,234 | 34.57% | 50.1575 | 64.1964 | 69.4763 | 3,387 | 7.85 | 525.2 / 918 |
| MOT20 | Fusion | 18,462 / 53,234 | 34.68% | 50.1665 | 64.2035 | 69.4865 | 3,389 | 6.45 | 491.3 / 968 |

On MOT17 test, fusion gained 14 small-box matches and lost 0.0703 HOTA points. The tracker missed 17 fewer boxes and emitted 33 more false positives. Detector throughput fell from 42.06 to 17.59 FPS, while pipeline P95 latency rose from 65.67 to 103.54 ms.

On MOT20, fusion gained 57 small-box matches and 0.0090 HOTA points. The tracker missed 153 fewer boxes and emitted 36 more false positives. Detector throughput fell from 38.43 to 15.97 FPS, while pipeline P95 latency rose from 209.11 to 226.73 ms. PyTorch reserved memory rose by 50 MiB, while peak allocated memory fell by 34 MiB in this pass.

Keep full-image 1280 as the default for this YOLO11m/P3 configuration. Small-person Recall rose by 0.34 and 0.11 percentage points on the two held-out splits, with two additional ID switches on each and a pipeline throughput loss of 41.0% and 17.8% respectively. The experiment uses eager FP16; TensorRT fusion was outside scope.

Six tests passed. The archived baseline rows reproduced exactly in the comparison CSVs, and the tune lock, complete frame counts, timing denominators and per-sequence detection totals were verified.

## Reproduce

Run `python eval_tile_fusion.py` with the same data and CUDA environment as the [tile experiment](../tiles/REPORT.md). The script writes the [tune lock](locked.json) before processing either held-out split and resumes from completed sequence checkpoints under `runs/tile_fusion`. The published files contain [all nine tune candidates](tune.csv), [Recall and performance](recall_performance.csv), and [TrackEval](trackeval.csv).
