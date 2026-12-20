# Offline short-gap interpolation

This experiment reuses the saved Experiment D `P3_fastcond_cmc` tracks with `sparseOptFlow` at downscale 4. Both arms use the same detections, associations and ground truth. Interpolation fills a bounded gap between two observations of the same ID by linearly interpolating box coordinates. It neither joins IDs nor extrapolates a track, and requires the later observation to be available.

- MOT17 tune covers 532 frames from the seven FRCNN sequences. Selection compares caps of 1, 3 and 5 missing frames using combined HOTA, breaking ties in favor of the shorter cap. Gap 0 is the original-track control.
- The locked cap and the control are evaluated on the 2,659-frame MOT17 held-out split and all 8,931 labeled frames from the four MOT20 training sequences used for external validation.
- Counting uses bottom centers, a 1%-of-height buffer, two-frame side confirmation and finite line segments. MOT17 reuses the two lines per sequence previously chosen from the first 40% of GT. MOT20 uses a horizontal and vertical image midpoint with both ends inset by 2%, without selecting lines from MOT20 labels. Count MAE averages absolute IN and OUT errors per line. Event F1 uses the existing same-direction matching tolerance of 0.5 s and 10% of image height.

## Results

| MOT17 tune cap | Added boxes | HOTA | IDF1 | MOTA | IDSW | Count MAE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 67.7816 | 81.8537 | 71.1981 | 50 | 0.2500 |
| 1 | 19 | 67.8040 | 81.8643 | 71.2062 | 48 | 0.2500 |
| 3 | 55 | 67.8482 | 81.9523 | 71.3025 | 48 | 0.2500 |
| **5** | 121 | **67.9242** | **82.0546** | **71.4870** | **47** | 0.2500 |

| Evaluation split | Cap | HOTA | IDF1 | MOTA | IDSW | FN | FP | Count MAE | Event F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MOT17 test | 0 | 58.0271 | 69.4719 | 61.2986 | 195 | 14,376 | 6,344 | 0.9286 | 0.8531 |
| MOT17 test | 5 | 58.3086 | 69.7349 | 61.8223 | 173 | 13,971 | 6,488 | 0.9286 | 0.8531 |
| MOT20 | 0 | 50.5128 | 64.2907 | 70.2489 | 3,057 | 308,241 | 26,262 | 20.2500 | 0.7803 |
| MOT20 | 5 | 50.7033 | 64.4498 | 70.6084 | 2,917 | 303,559 | 27,005 | 20.2500 | 0.7797 |

On MOT17 test, 580 interpolated boxes reduced misses by 405 and switches by 22, with 144 additional false positives. On MOT20, 5,592 interpolated boxes reduced misses by 4,682 and switches by 140, with 743 additional false positives. HOTA gained 0.2815 and 0.1905 points respectively. DetA gained 0.3619 and 0.2652 points, while AssA gained 0.1997 and 0.1276 points. Interpolation preserves emitted IDs. Some evaluated switches disappear when previously unobserved frames are matched.

No line changed its directional counts in either held-out split. MOT17 had 143 GT crossings and 26 summed directional count errors. MOT20 had 1,835 GT crossings and 324 summed errors. MOT20 lost one matched event on the horizontal line in MOT20-02, so temporal/spatial event F1 fell by 0.0006 even though the counts stayed the same.

The fixed setting improved offline tracking in both datasets for this replay, with a small false-positive cost and no counting benefit. It was evaluated on a single saved tracker configuration. The MOT20 midpoint lines are an external counting probe, and their raw MAE is specific to that protocol and crossing volume.

## Reproduce

With the existing data and the saved replay directories from [Experiment D](../exp_d/REPORT.md), run `python eval_gap_fill.py`. The script records the tune choice in `locked.json` before evaluating either held-out split. It writes interpolated tracks under `runs/gap_fill` and publishes the [per-sequence TrackEval metrics](trackeval.csv), [counting summary](counting.csv), and [per-line counts](counting_by_line.csv). The interpolation function is carried over unchanged from `opt/v2` commit `a4a2219`.
