# YOLO detector strengthening

Keep the fine-tuned YOLO11s checkpoint and compare five inference policies
on the same 532 MOT17 Tune frames. The candidates are single-pass 640,
960 and 1280, 640 plus 960, and 640 plus four overlapping 640-input
tiles. Tile width and height are 60% of the image dimensions. Reject
tile boxes touching an internal edge within four pixels.

Each pass uses person class 0, confidence 0.10, per-pass NMS IoU 0.70,
and at most 300 boxes. Fusion concatenates boxes in original image
coordinates and applies score-ordered NMS at IoU 0.55, keeping at most
300. Scores come from the pass that produced each surviving box.

Select by combined F1 of candidates scoring at least 0.25, then higher
recall and shorter detection time for ties. Candidate metrics use
one-to-one IoU matching at 0.50 against valid pedestrian GT. Unmatched
candidates count against precision, including any detections that a
formal evaluation might ignore due to matching distractor labels.
These are coverage diagnostics rather than detector AP or TrackEval.
The lock file records the choice before running either held-out check.

## Held-out checks

- Sample source frames 1, 21, 41, and so on across all four MOT20
  sequences. Compare the selected policy with the existing validated
  640 cache using the same candidate diagnostic. The sample has no
  temporally contiguous tracks, so it supports detection comparisons.
- Run the complete held-out MOT17 half on B0 and P3. Both receive the
  same replacement detections. The existing B0 and optimized P3 runs
  provide the 640 reference. ByteTrack, the original frozen OSNet,
  the 0.25 gated association weight and motion/protection settings
  stay fixed. Evaluate both with TrackEval and fixed split-local GT.

Detection-stage time includes model preprocessing, inference,
postprocessing and transfer to CPU, plus fusion when enabled. It
excludes image decode, OSNet and tracker updates. Timing is descriptive
and not comparable to the Phase 2 disk-to-tracks benchmark.

## Reproduce

Use the existing MOT17/MOT20 data and the published locked results.
The external comparison requires the original MOT20 cache and manifest.

```powershell
.venv/Scripts/python detector_strengthening.py tune
.venv/Scripts/python detector_strengthening.py external
.venv/Scripts/python detector_strengthening.py test
.venv/Scripts/python plot_detector_strengthening.py
.venv/Scripts/python -m unittest test_detector_strengthening
```
