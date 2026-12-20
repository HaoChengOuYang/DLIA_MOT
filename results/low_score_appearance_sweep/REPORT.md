# OSNet appearance-threshold sweep

MOT17 tune uses all 532 frames across seven sequences. All arms share the cached YOLO11m full-image 1280 detections, OSNet vectors and CMC warps. P3's high-confidence scores, motion, appearance-memory update policy and existing location gate remain fixed. The control uses a detector and ByteTrack floor of 0.10. Recovery arms lower both floors to 0.02 and require the same IoU and Kalman position checks from the prior experiment, plus cosine similarity of 0.60, 0.65, 0.70, 0.75, 0.80, 0.85 or 0.90. The extra appearance check is limited to newly eligible low-score pairs.

Heavy Recall measures tracked boxes matched one-to-one at IoU ≥0.50 to GT pedestrians with visibility below 0.25. False positives use TrackEval CLEAR FP. The promotion rule is unchanged relative to the 0.10 control. Combined HOTA must improve by at least 0.05 points, DetA must hold or improve, heavy Recall must rise, and CLEAR FP may increase by at most 10%. If several settings qualify, selection prioritizes HOTA, heavy matches, fewer FP and the higher cutoff in that order.

| Cosine cutoff | Heavy matches / GT | Heavy Recall | CLEAR FP | DetA | HOTA |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.10 score-floor baseline, no appearance gate | 1,390 / 2,753 | 50.4904% | 1,027 | 62.5899 | 69.7375 |
| 0.60 | 1,419 / 2,753 | 51.5438% | 1,127 | 62.4983 | 69.6235 |
| 0.65 | 1,419 / 2,753 | 51.5438% | 1,112 | 62.5537 | 69.6920 |
| 0.70 | 1,421 / 2,753 | 51.6164% | 1,094 | 62.5979 | 69.7417 |
| 0.75 | 1,407 / 2,753 | 51.1079% | 1,080 | 62.5199 | 69.7200 |
| 0.80 (prior fixed cutoff) | 1,398 / 2,753 | 50.7810% | 1,063 | 62.5449 | 69.7363 |
| 0.85 | 1,390 / 2,753 | 50.4904% | 1,042 | 62.5416 | 69.7094 |
| 0.90 | 1,390 / 2,753 | 50.4904% | 1,035 | 62.5631 | 69.7212 |

The highest tune HOTA occurs at cosine 0.70. Relative to the 0.10 control, it recovers 31 more heavy-occlusion boxes and adds 67 CLEAR FP. DetA rises by 0.0080 and HOTA by 0.0042 points. Relative to the fixed 0.80 cutoff, it recovers 23 more heavy-occlusion boxes and adds 31 FP, with HOTA higher by 0.0054 points. No cutoff meets the promotion rule, so the 0.10 baseline remains the default and neither held-out split is run. Both archived controls reproduced exactly on the main aggregate metrics. Three gate tests passed.

Run `python eval_low_score_appearance_sweep.py`. See [tune results](tune.csv) and [the gate decision](locked.json).
