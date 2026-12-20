# Line-crossing counting and movement analysis on MOT17

Phase 1 adds two-direction line counting and motion-direction analysis on
top of the five locked, optimized trackers. No tracker was re-run. The
counts use the evaluated MOT files in `results/association/<M>/tracks`.
They are compared with counts from MOT17 ground truth on the same 2,659
test frames.

## Protocol

- Tracks are counted at the bounding-box bottom centre, `((x1+x2)/2, y2)`.
- A virtual line is a segment A→B in original image pixels. Crossing to
  the left of A→B (positive cross product, image y downward) is **IN**.
  The opposite crossing is **OUT**. Swap A and B to reverse the
  directions.
- Anti-jitter rule, locked before any tracker output was counted:
  - Hysteresis band of 1 % of image height (10.8 px at 1080p, 4.8 px at
    480p). Points inside the band keep their previous side.
  - 2 consecutive observations are required on the new side.
  - The motion must intersect the finite segment.
  - State is kept per ID across missing frames. A new ID starts with an
    unknown side.
- Line selection used **train-split GT only** (frames 1..floor(0.4 N)) and
  no tracker output (`select_lines.py`). Candidates were horizontal and
  vertical full-width lines at 5 % steps from 20 % to 90 %. For each
  sequence, the best horizontal line and the best vertical line by
  train-split GT crossings were kept. This gives 14 lines, 28
  line-direction cells per method and 143 GT test crossings.
- GT counting uses only pedestrian rows (consider flag 1, class 1), the
  same class that TrackEval scores. It applies the same rule as the
  trackers.
- MAE is the mean absolute count error over the 28 line-direction cells.
- Event matching is one-to-one (Hungarian) with the same direction,
  ≤ 0.5 s and ≤ 10 % of image height between crossing points. It
  separates errors that cancel in the totals.
- MOT17-05, 10, 11 and 13 have moving cameras. Image-space lines on these
  sequences count motion relative to the camera, so they are reported
  separately from the static sequences 02, 04 and 09.

## Results (locked rule)

|Method|GT crossings|Predicted|MAE|MAE IN|MAE OUT|Net-flow MAE|Bias|Σ\|err\| / GT|Event P|Event R|Event F1|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|B0|143|152|**2.5357**|2.2857|2.7857|2.3571|+0.3214|**49.65 %**|0.6053|0.6434|0.6237|
|B1|143|160|2.6786|2.3571|3.0000|2.3571|+0.6071|52.45 %|0.6000|0.6713|**0.6337**|
|P1|143|159|2.7143|2.3571|3.0714|2.4286|+0.5714|53.15 %|0.5975|0.6643|0.6291|
|P2|143|165|2.7143|2.5000|2.9286|2.2857|+0.7857|53.15 %|0.5879|0.6783|0.6299|
|P3|143|164|2.7500|2.5000|3.0000|**2.2143**|+0.7500|53.85 %|0.5854|0.6713|0.6254|

|Subset|B0|B1|P1|P2|P3|
|---|---:|---:|---:|---:|---:|
|Static 02/04/09, 6 lines, 43 GT crossings: MAE|2.6667|2.2500|2.2500|2.2500|**2.1667**|
|Static: event F1|0.5769|**0.6286**|**0.6286**|0.6168|0.6226|
|Moving 05/10/11/13, 8 lines, 100 GT crossings: MAE|**2.4375**|3.0000|3.0625|3.0625|3.1875|
|Moving: event F1|**0.6492**|0.6364|0.6294|0.6368|0.6269|

![Counting summary](counting.png)

Paired bootstrap over the 14 lines (10,000 resamples) of MAE versus B0:

|Method|ΔMAE|95 % CI|Lines better / worse / tied|
|---|---:|---:|---:|
|B1|+0.1429|−0.2857 to +0.6071|3 / 6 / 5|
|P1|+0.1786|−0.2509 to +0.6071|3 / 7 / 4|
|P2|+0.1786|−0.3214 to +0.8214|2 / 2 / 10|
|P3|+0.2143|−0.3214 to +0.8571|3 / 4 / 7|

## Interpretation

- Every confidence interval includes zero, so the five trackers do not
  differ reliably in counting accuracy. 143 GT crossings over 14 lines is
  a small sample.
- P3 had the lowest MAE on static cameras (2.17 vs 2.67 for B0) and the
  lowest net-flow error overall. B0 had the lowest MAE on moving cameras.
  On moving cameras, the ReID variants produced more crossings.
- The ReID methods recall slightly more GT crossings: 95–97 matched
  versus 92 for B0. They also add more false crossings: 64–68 versus 60.
  This matches the tracking result, where gated P3 has fewer switches but
  is no better on the moving sequences 10, 11 and 13.
- Shared detection and box-geometry errors dominate the counting error,
  not identity errors (`causes.csv`, IoU ≥ 0.5 attribution).

  |Cause (summed over five methods)|Events|
  |---|---:|
  |FP: person matched to GT but GT did not cross (box jitter, amodal GT box)|195|
  |FN: person not detected at the crossing|169|
  |FP: no GT pedestrian under the box|95|
  |FN: other, suppressed by the band, confirmation or extent|40|
  |FN: ID switch near the line|30|
  |FP: timing or position mismatch|18|
  |FP: double count after an ID switch|11|
  |FP: box on an ignored or non-pedestrian GT region|5|

  ID switches near the line account for 5–8 missed crossings per method.
  B0 has the most at 8, and P2 and P3 have the fewest at 5.
- The largest single error is MOT17-04 `horizontal_30`: GT 9 IN / 2 OUT,
  B0 20 / 12, P3 19 / 12. At this depth the detector's box bottom varies
  by more than 50 px for people standing near the line. MOT17 GT boxes are
  amodal and stay fixed. For example, B0 ID 6 is a stationary person
  with GT bottom 294–295 px and line y = 324 px. Its predicted bottom
  moved between 306 and 362 px, and it was counted five times.

## Anti-jitter sensitivity (descriptive only)

`sensitivity.csv` recounts GT and all methods under other rules. Wider
bands also remove GT crossings, so MAE is not comparable across rows. Use
Σ|err| / GT instead. These rows were not used to choose the locked rule.

|Rule|GT crossings|B0|B1|P1|P2|P3|
|---|---:|---:|---:|---:|---:|---:|
|No band, confirm 1|186|101.6 %|109.1 %|110.2 %|106.5 %|105.9 %|
|**1 % band, confirm 2 (locked)**|143|49.7 %|52.4 %|53.1 %|53.1 %|53.8 %|
|1 % band + 0.2 × box-height band|86|43.0 %|47.7 %|48.8 %|**40.7 %**|43.0 %|
|1 % band, once per ID and direction|138|44.9 %|44.9 %|45.7 %|**42.8 %**|43.5 %|
|2 % band, confirm 3|122|39.3 %|38.5 %|39.3 %|**37.7 %**|**37.7 %**|

Without hysteresis the error exceeds 100 %, so the anti-jitter rules are
necessary. The ranking changes with the rule. P2 and P3 lead under
stronger anti-jitter settings and B0 leads under the locked rule. This is
consistent with the bootstrap result that no method is reliably better.
A box-height-relative band (`--margin-rel`) is available for deployment.
It should be chosen on tune-split tracks, which are not stored in the
repository.

## Movement direction

Each track's bottom-centre velocity over a 0.5 s window gets one of eight
compass labels. The label is STOP below 0.15 box heights per second. All
five methods recover the GT dominant direction on 7/7 sequences, except
P1 on MOT17-11 (SE instead of W). The total-variation distance to the GT
direction distribution is 0.140–0.142 for all methods. It is higher on
static cameras (≈0.20) because GT keeps fully occluded standing people
that no tracker outputs. GT is STOP for 58.5 % of track-frames on
MOT17-02, versus about 30 % for the trackers. See `directions.csv`.

## Videos

`videos/` contains `B0`, `B1`, `P1`, `P2`, `P3` and `GT_counting.mp4`.
Each covers all seven test halves at 1280 × 720 and 30 fps playback,
3,213 frames. They show boxes, IDs, 2 s bottom-centre trajectories,
velocity arrows with direction labels, both lines with their IN side,
running IN / OUT counts with the GT count for comparison, and a flash at
each counted crossing. `grid_static.mp4` shows GT and the five methods
side by side on the three static sequences. Each render recomputes the
counts and asserts that they equal `counts.csv`. The video rate is
playback speed, not inference speed.

## Reproduce

```bash
python -m unittest -v test_counting
python select_lines.py          # train-split GT -> configs/count_lines.json
python eval_counting.py         # counts, events, summary, bootstrap, causes, directions
python plot_counting.py         # counting.png
python demo_counting.py         # five methods + GT + static grid
# custom line on any MOT file:
python demo_counting.py --tracks results/association/P3/tracks/MOT17-04-FRCNN.txt \
    --images data/raw/MOT17/train/MOT17-04-FRCNN/img1 --fps 30 --first-image 526 \
    --line 0,600,1920,600 --out results/counting/videos/custom.mp4
```

In custom mode, `--first-image` is the image index (1-based, sorted by
name) for track frame 1. MOT17 test-half tracks start at floor(N/2)+1.
