# Where detector coverage is lost on MOT17 tune

The locked YOLO11m checkpoint was evaluated at full-image 1280 on all 532 MOT17 tune frames (seven sequences). The same forward pass supplied decoded boxes before score filtering, boxes scoring above 0.10, and the stock NMS output (`iou=0.70`, `max_det=300`). Every frame stayed below the cap. No model or tracker changes enter this diagnosis.

Coverage means at least one box with IoU ≥0.50 for a GT pedestrian. GT boxes are checked independently, so one candidate can cover two neighboring GT boxes in this diagnostic. The overlap subset contains GT pedestrians with at least 20% of their box area overlapping a second valid pedestrian. The heavy-occlusion subset uses GT visibility below 0.25. Counts refer to GT instances across frames.

| GT subset | GT | No decoded candidate | Lost at score cutoff | Lost at NMS | Covered after NMS |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 12,461 | 535 | 890 | 107 | 10,929 |
| Overlapping | 7,846 | 198 | 692 | 87 | 6,869 |
| Visibility <0.25 | 2,753 | 373 | 498 | 58 | 1,824 |

For heavy-occlusion misses, 871 of 929 GT instances lost coverage before NMS. The same pattern holds for the overlapping subset (890 of 977 misses). The experiment therefore proceeds to visibility-weighted training. Soft-NMS and full held-out replay are outside this pilot.

The training pilot uses the same YOLO11m starting checkpoint, two epochs at 1280, 256 MOT17 training images and the same 256 CrowdHuman training images per arm. MOT17 sampling is uniform in one arm and weights frames with at least one GT pedestrian below 0.25 visibility fourfold in the other. No tune frame enters either training set. The last checkpoint is used for both arms. Detector Recall uses one-to-one matching at IoU ≥0.50 and confidence ≥0.45. The detector FP column counts boxes unmatched against valid pedestrian GT. P3 settings are fixed for the tune TrackEval comparison.

| Sampling | MOT17 train heavy frames / boxes | Heavy matches / GT | Heavy Recall | Detector FP | P3 DetA | P3 HOTA | P3 IDF1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | 235 / 1,209 | 1,140 / 2,753 | 41.41% | 784 | 61.5064 | 68.3738 | 83.1692 |
| Visibility weighted | 251 / 1,255 | 1,083 / 2,753 | 39.34% | 787 | 60.8721 | 68.0968 | 83.0688 |

The tested weighting lowered heavy Recall by 2.07 percentage points, DetA by 0.6343 points and HOTA by 0.2770 points. Most uniformly sampled MOT17 frames already contained an occluded GT pedestrian, so the binary frame weight raised the number of heavily occluded GT boxes only from 1,209 to 1,255. This one-seed, two-epoch pilot does not support promoting the tested checkpoint to full MOT17 test or MOT20. Raw subgroup matching and tracker scores are in [sampling detector results](sampling_detector.csv) and [sampling TrackEval](sampling_trackeval.csv).

## Reproduce

Run `python eval_detector_nms.py` followed by `python train_detector_occlusion.py` from the repository root. The [diagnosis CSV](diagnosis.csv) contains all seven sequences and the combined result. Candidate caches, checkpoints and generated image manifests are kept under `runs/`.
