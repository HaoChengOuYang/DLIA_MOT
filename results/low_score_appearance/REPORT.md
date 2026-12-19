# Appearance and position gating for low-score pedestrian boxes

All arms use the same YOLO11m full-image 1280 detections, CMC transforms and P3 high-score OSNet features. The appearance arm adds OSNet embeddings for scores at or below 0.10 in a separate cache. Low-confidence detections do not update P3's appearance memory. The two controls do not use the additional embeddings.

The gate is applied per track–detection pair in ByteTrack's second association. The 0.02 arm with appearance keeps the existing IoU ≥0.50 and position gate (squared Mahalanobis distance ≤5.9915). An additional low-score pair needs cosine similarity ≥0.80 to the track's existing P3 appearance template. Missing features or templates reject the extra pair. Scores above 0.10 bypass the new gate. The appearance cutoff is fixed before this comparison and is not swept on tune.

Heavy Recall is the share of GT pedestrians with visibility below 0.25 matched to an emitted track box at IoU ≥0.50 in one-to-one assignment. False positives are TrackEval CLEAR FP. Promotion uses the existing tune rule relative to 0.10: HOTA must gain at least 0.05, DetA must hold or improve, heavy Recall must increase, and CLEAR FP may rise at most 10%.

| MOT17 tune (532 frames) | Heavy matches / GT | Heavy Recall | CLEAR FP | DetA | HOTA | IDF1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.10 baseline | 1,390 / 2,753 | 50.4904% | 1,027 | 62.5899 | 69.7375 | 83.7182 |
| 0.02 position | 1,485 / 2,753 | 53.9412% | 1,277 | 62.5668 | 69.6346 | 83.2485 |
| 0.02 position + appearance | 1,398 / 2,753 | 50.7810% | 1,063 | 62.5449 | 69.7363 | 83.6609 |

Relative to the position-only arm, appearance gating removes 214 false positives and 87 heavy-occlusion matches. Relative to 0.10 it recovers eight extra heavy-occlusion boxes, adds 36 false positives, and changes HOTA by −0.0012 and DetA by −0.0450. The setting did not pass the promotion rule. The 0.10 control is retained and neither held-out split was run. Both controls reproduced the archived tune metrics. Two unit tests cover per-track position checks and rejection of inconsistent or missing low-score features.

Use `python eval_low_score_appearance.py` to reproduce. The [per-sequence table](tune.csv) and [decision record](locked.json) preserve the three-arm comparison.
