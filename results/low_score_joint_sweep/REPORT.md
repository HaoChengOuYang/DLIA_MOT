# Joint Kalman and OSNet gate sweep

The 532-frame MOT17 tune split uses the cached YOLO11m full-image 1280 detections, high- and low-score OSNet features, and CMC transforms from the previous experiment. The control retains the 0.10 detector and ByteTrack floors. All 20 treatment arms use 0.02 and match newly admitted low-score detections with both position and appearance gates. The grid combines squared two-coordinate Kalman Mahalanobis cutoffs 2.3026, 4.6052, 5.9915 and 9.2103 with OSNet cosine cutoffs 0.65, 0.675, 0.70, 0.725 and 0.75. The second-pass IoU threshold and all other P3 settings are fixed.

Heavy Recall measures one-to-one coverage of GT pedestrians with visibility <0.25 by output tracks at IoU ≥0.50. False positives are TrackEval CLEAR FP. The prior tune rule requires HOTA ≥+0.05 points versus 0.10, nondecreasing DetA, increased heavy Recall and at most 10% more CLEAR FP. Eligible arms rank by HOTA, then heavy matches, fewer FP, stricter appearance and tighter position gates. The previously tested 5.9915 / 0.70 pair is rerun as a control.

| Kalman cutoff | OSNet cutoff at highest HOTA | Heavy matched / GT | Heavy Recall | CLEAR FP | DetA | HOTA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.10 score-floor baseline | — | 1,390 / 2,753 | 50.4904% | 1,027 | 62.5899 | 69.7375 |
| 2.3026 | 0.70 | 1,421 / 2,753 | 51.6164% | 1,091 | 62.6065 | 69.7460 |
| 4.6052 | 0.70 | 1,421 / 2,753 | 51.6164% | 1,094 | 62.5979 | 69.7417 |
| 5.9915 | 0.70 | 1,421 / 2,753 | 51.6164% | 1,094 | 62.5979 | 69.7417 |
| 9.2103 | 0.70 | 1,421 / 2,753 | 51.6164% | 1,096 | 62.5896 | 69.7369 |

The highest-HOTA arm adds 31 heavy-occlusion matches and 64 CLEAR FP versus the 0.10 baseline. DetA gains 0.0166 and HOTA gains 0.0085. Compared with the prior 5.9915 / 0.70 arm, tightening the position gate to 2.3026 preserves the same heavy Recall and drops three FP. The 0.675 cosine cutoff recovers 38 extra heavy-occlusion boxes versus the baseline at every position cutoff, while all four settings reduce both DetA and HOTA.

No combination passes tune promotion. Both historical controls reproduced on the checked metrics and all four gate tests passed. Keep the 0.10 score-floor baseline; the two held-out splits were not run.

Run `python eval_low_score_joint_sweep.py`. See the [per-sequence grid](tune.csv) and [decision record](locked.json).
