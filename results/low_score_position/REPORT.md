# Position-gated low-score recovery

All three arms reuse the same YOLO11m full-image 1280 detections, OSNet features, and camera motion compensation warps from the prior low-score experiment. The only change is ByteTrack's second-stage association. The position gate applies to the additional detections admitted by lowering the score floor from 0.10 to 0.02. For those detections, a candidate pair must pass the usual IoU ≥0.50 rule and have a squared Mahalanobis distance ≤5.9915 between the detected center and the camera-compensated Kalman position prediction. The cutoff is the conventional 95% two-coordinate gate. Detections above 0.10 are exempt from the added position check. The gate is applied per track–detection pair before assignment.

| MOT17 tune (532 frames) | Heavy matches / GT | Heavy Recall | CLEAR FP | DetA | HOTA | IDF1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.10 baseline | 1,390 / 2,753 | 50.4904% | 1,027 | 62.5899 | 69.7375 | 83.7182 |
| 0.02 without position gate | 1,485 / 2,753 | 53.9412% | 1,279 | 62.5586 | 69.6299 | 83.2416 |
| 0.02 with position gate | 1,485 / 2,753 | 53.9412% | 1,277 | 62.5668 | 69.6346 | 83.2485 |

The gate removes two CLEAR false positives relative to unrestricted 0.02 while preserving all 95 additional heavy-occlusion matches. Most of the extra false positives survive the location check and the gated arm still scores 0.1029 lower in HOTA than the 0.10 baseline. The 0.10 baseline is retained. No arm advances to MOT17 test or MOT20 under the previous promotion rule (+0.05 HOTA, nondecreasing DetA, higher heavy Recall, and at most 10% more CLEAR FP).

Heavy GT means visibility below 0.25, matched one-to-one to emitted tracks at IoU ≥0.50. Both controls reproduced their archived aggregate results exactly on HOTA, DetA, CLEAR FP and heavy-occlusion counts. The unit test checks that a position decision is specific to the candidate track and applies only to the additional low-score matches. Run `python eval_low_score_position.py` from the repository root. See [per-sequence results](tune.csv) and [selection record](locked.json).
