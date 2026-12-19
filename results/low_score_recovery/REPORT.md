# Low-score pedestrian recovery

The experiment fixes the YOLO11m checkpoint, full-image 1280 FP16 inference, NMS IoU 0.70 and 300 final boxes per frame. P3 keeps its existing high/new-track threshold 0.45, appearance policy and weights, protection and motion settings, and CMC at downscale 4. Only the detector confidence floor and ByteTrack low-score floor vary, each over 0.02, 0.05 and 0.10.

All arms share detections from one pass at 0.02, OSNet features for the unchanged high-confidence boxes, and CMC warps from those same high-confidence boxes. A low-score candidate can enter ByteTrack's second association only when it passes both gates. The nine pairs yield three effective floors. Lowering the detector gate alone leaves an unchanged 0.10 tracker gate in force, and lowering the tracker gate alone cannot recover boxes missing from the detector output. The CSV includes all nine pairs, with equivalent pairs sharing the same replay.

Heavy-occlusion Recall measures emitted tracks matched one-to-one to GT pedestrians with visibility below 0.25 at IoU ≥0.50. The selection FP is TrackEval CLEAR FP. `unmatched_tracks` is also recorded from direct matching to valid pedestrian GT, and may differ because TrackEval handles ignore classes separately.

The tune promotion rule requires combined HOTA to improve by at least 0.05 points, DetA to hold or improve, strictly more recovered heavy-occlusion GT boxes, and CLEAR FP at most 10% above control. Among eligible settings, select by HOTA, then heavy-occlusion matches, then fewer CLEAR FP. MOT17 test and MOT20 are evaluated only if an arm passes tune. The run records the settings in `locked.json` before reading either held-out split.

## MOT17 tune results

All seven sequences and 532 frames were evaluated. The low-score floors are score values on the 0–1 scale; the following metrics cover P3 output tracks.

| Effective floor | Heavy matches / GT | Heavy Recall | CLEAR FP | DetA | HOTA | IDF1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.10 (control) | 1,390 / 2,753 | 50.49% | 1,027 | 62.5899 | 69.7375 | 83.7182 |
| 0.05 | 1,419 / 2,753 | 51.54% | 1,114 | 62.3997 | 69.4919 | 83.0800 |
| 0.02 | 1,485 / 2,753 | 53.94% | 1,279 | 62.5586 | 69.6299 | 83.2416 |

The lowest floor recovered 95 additional heavy-occlusion boxes alongside 252 additional CLEAR false positives. Both lower floors reduced HOTA and DetA. No setting met the promotion rule, so the control is retained and neither held-out split was run. All nine threshold masks were checked against the three effective masks over the representable FP16 scores in [0,1]. The [per-sequence CSV](tune.csv) contains all nine requested pairs and [the selection record](locked.json) preserves the no-promotion decision.

Run `python eval_low_score.py` from the repository root. The script stores caches and tracks under `runs/low_score_recovery`.
