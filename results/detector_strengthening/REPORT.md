# Detector inference strengthening

The 640 + 960 fusion selected on MOT17 Tune improved both stock ByteTrack
and P3 on the complete 2,659-frame held-out MOT17 split. It also recovered
more valid GT boxes on a separate MOT20 frame sample. The YOLO weights
were unchanged. Fusion runs the fine-tuned YOLO11s at two resolutions
and merges detections with NMS before tracking.

| Tracker | Detector | HOTA ↑ | IDF1 ↑ | MOTA ↑ | IDSW ↓ |
|---|---|---:|---:|---:|---:|
| B0 | 640 | 45.9613 | 53.5181 | 40.5129 | 697 |
| B0 | 640 + 960 | 49.2121 | 58.1242 | 43.9177 | 607 |
| P3 | 640 | 46.2820 | 54.4755 | 40.6221 | 635 |
| P3 | 640 + 960 | 49.2459 | 58.0233 | 43.7919 | 576 |

P3 gained 2.9639 HOTA points and 3.5478 IDF1 points with 59 fewer
switches, 1,207 fewer misses and 447 fewer false positives. The largest
HOTA gains were in MOT17-04 (+5.92) and MOT17-10 (+4.16), while 02,
05 and 11 declined. With the same fused detections, P3 saved 31
switches versus B0. B0 retained slightly higher IDF1 and MOTA.

![Tune and independent MOT20 detection comparison](detector_comparison.png)

On Tune, fusion improved high-score candidate F1 from 77.54% to 79.19%
and recall from 77.05% to 79.11%. Mean detection-stage time was 63.25 ms
versus 31.78 ms for 640 alone. The 960 single-pass candidate achieved
79.05% F1 in 31.22 ms on Tune. These times are from the detector-only
comparison. The 960 candidate did not enter held-out tracking.

On the fixed 449-frame MOT20 sample across all four sequences, matched
GT boxes rose from 11,326 to 15,201 out of 56,959.
High-score candidate recall rose from 19.88% to 26.69%, and precision
fell from 82.94% to 80.50%. In MOT20-05 recall rose from 11.97% to
16.56%. This verifies improved detection coverage on the sampled
frames. Identity continuity on MOT20 with fused detections remains
unmeasured.

All 2,659 replacement detection records and both trackers' MOT rows
passed frame alignment, finite-box and per-frame ID checks. The 24
unit and regression tests passed. The previous locked results and
the Phase 5 draft are separate from this experiment.

See the [protocol](PROTOCOL.md), [Tune comparison](tune.csv),
[MOT17 tracking deltas](comparison.csv), [MOT17 candidate coverage](test_candidates.csv),
[MOT20 sample results](mot20_stride20.csv), and [test hashes](test_manifest.json).
