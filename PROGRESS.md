# B0 baseline — 2026-12-14

Completed on RTX 4060 Laptop with the team's YOLO11s best.pt from f846882.
The detector was used as supplied. Stock Ultralytics ByteTrack, no OSNet,
no adaptive prediction or appearance memory. See README for commands.

The 60-frame MOT17-02 tune smoke test was separate from all results below.
Local second-half evaluation, seven MOT17 FRCNN sequences, 2,659 frames.
TrackEval combined scores on a 0–100 scale, with counts in the last four columns.

|Sequence|HOTA|IDF1|MOTA|IDSW|FP|FN|Frag|
|---|---:|---:|---:|---:|---:|---:|---:|
|02|31.28|35.88|19.45|211|3110|4664|246|
|04|52.74|60.99|47.13|167|5877|6764|192|
|05|44.17|57.07|44.07|63|679|1139|62|
|09|46.68|59.04|53.32|36|238|1076|44|
|10|40.73|47.49|36.76|140|1292|2328|153|
|11|51.25|58.43|58.27|20|349|1520|37|
|13|31.82|42.82|22.05|60|641|1774|84|
|Combined|45.96|53.52|40.51|697|12186|19265|818|

TrackEval used 54,042 valid pedestrian boxes. The detector conversion drops
three boxes from MOT17-10, original frames 366–368, ID 45, because clipping
leaves at most one pixel of width. This accounts for the C1 count of 54,039.

Both unit tests passed. All seven native videos decoded with expected lengths.
MOT output had no duplicate IDs within frames. Re-evaluation reproduced the
same metrics.csv hash. The playback compilation decoded to 3,213 frames at
30 fps (107.1 s). Video rates describe playback, not inference throughput.

## B1 frozen OSNet x1.0 — 2026-12-14

The model uses the author's MSMT17 combine-all checkpoint in place of
Market-1501. The 60-frame tune run was a smoke test. A preliminary version
using raw IoU was replaced before the test run to preserve B0 score fusion.
The test used one fixed configuration (appearance 0.25, EMA update 0.10).
Both methods used the same seven detection files and split-local GT.

|Metric|B0|B1|B1 minus B0|
|---|---:|---:|---:|
|HOTA|45.9613|45.9745|+0.0132|
|IDF1|53.5181|53.4269|−0.0912|
|MOTA|40.5129|37.9908|−2.5221|
|IDSW|697|707|+10|
|FP|12186|14068|+1882|
|FN|19265|18736|−529|
|Frag|818|912|+94|

HOTA was nearly unchanged. AssA rose from 47.761 to 48.513 while DetA
fell from 45.168 to 44.541. The reduction in missed detections did not
offset the increase in false positives. MOT17-04 had 10 fewer switches,
while MOT17-02 had 21 more. The largest IDF1 decrease occurred on MOT17-05
(57.07 to 47.66). These aggregate results do not establish an occlusion
benefit. See [all sequences](results/b0_b1/comparison.csv).

## P1 motion prediction — 2026-12-14

|Method|HOTA|IDF1|MOTA|IDSW|FP|FN|Frag|
|---|---:|---:|---:|---:|---:|---:|---:|
|B0|45.9613|53.5181|40.5129|697|12186|19265|818|
|B1|45.9745|53.4269|37.9908|707|14068|18736|912|
|P1|45.8664|53.4065|38.0056|698|14049|18756|915|

P1 reduced switches by nine versus B1, including eight fewer on MOT17-02
but seven more on MOT17-04. Aggregate HOTA fell by 0.1081 points. B0
retained the fewest ID switches. On 51,729 eligible GT-history predictions,
mean center error fell from 2.011 to 1.857 px and mean IoU rose from 0.9299
to 0.9328. The isolated gain did not translate to higher tracking HOTA.

Nine tests passed. All seven P1 track files matched replay exactly.
Disabling motion reproduced B1 on all sequences. Verified the seven native
videos and both 3,213-frame compilations. The [comparison](results/p1/comparison.csv)
reports P1 minus each baseline for each sequence and TrackEval's combined row.

## P2 appearance protection — 2026-12-14

|Method|HOTA|IDF1|MOTA|IDSW|FP|FN|Frag|Same ID after visibility dip|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|B0|45.9613|53.5181|40.5129|697|12186|19265|818|27/96|
|B1|45.9745|53.4269|37.9908|707|14068|18736|912|31/96|
|P1|45.8664|53.4065|38.0056|698|14049|18756|915|29/96|
|P2|45.2965|53.2068|38.9105|696|13492|18826|883|27/96|

The primary contrast is P2 versus B1. P2 reduced switches by 11, false
positives by 576 and fragmentations by 29. It added 90 misses. HOTA fell
by 0.6780 points and IDF1 by 0.2201. MOT17-10 saw 21 fewer switches while
MOT17-02 saw eight more. These results do not establish improved identity
recovery after occlusion. On the same 96 visibility dips, P2 had four fewer
same-ID recoveries and four more different-ID outcomes than B1.

Across eligible writes, P2 used the normal rule 26,376 times, slowed 6,868,
froze 8,430 and deferred initialization 7,745 times. Future tuning should
separately test delayed initialization on tune data. All four runs shared
the same detections and GT. P1 and P2 reused identical B1 embedding files.
See [per-sequence differences](results/p2/comparison.csv) and
[event-level outcomes](results/p2/visibility_events.csv).

## P3 combined tracking — 2026-12-14

P3 reused B0 detections and B1 OSNet descriptors across all 2,659 frames.
It scored 45.1655 HOTA, 52.8474 IDF1 and 38.8217 MOTA with 681 switches.
The [interaction analysis](results/p3/ANALYSIS.md) shows six fewer switches
than the additive prediction, with no corresponding HOTA or IDF1 improvement.
See the [five-way comparison](results/p3/comparison.csv) for sequence-level
effects and the [joint events](results/p3/joint_events.csv) for low visibility
with estimated turns or stops.

## Association tuning — 2026-12-14

All 21 tests passed. Ten B1 settings used 532 tune frames. The spatial
gate with unchanged 0.25 appearance weight won on combined tune HOTA.
Replayed five methods on the original 2,659 test frames. Original B0 and
B1 reproduced exactly. Gated B1 reduced FP but lost a little HOTA and
IDF1. Gated P3 led all five reruns with 46.2820 HOTA, 54.4755 IDF1,
40.6221 MOTA and 635 switches. See [analysis](results/association/REPORT.md).
Earlier videos and tables document the original policy.

## Optimized demos and MOT20 transfer — 2026-12-14

Verified six optimized MOT17 videos at 3,213 frames each. All 21 tests
passed. The five locked methods completed 8,931 MOT20 frames each.
P2 led on HOTA and IDF1 and had the fewest switches. B0 led on MOTA.
See the [transfer report](results/mot20/REPORT.md) and
[optimized montage](results/association/videos/all.mp4).

## Phase 1 counting and movement analysis — 2026-12-14

Locked rule: bottom-centre crossings, 1 % height hysteresis band,
2-frame confirmation and segment extent check. Lines are the best
horizontal and best vertical line per sequence by train-split GT
crossings. This gives 14 lines, 28 line-direction cells and 143 GT test
crossings. The five locked track files were counted unchanged.

|Method|Predicted|MAE|Static MAE|Moving MAE|Σ\|err\|/GT|Event F1|
|---|---:|---:|---:|---:|---:|---:|
|B0|152|2.5357|2.6667|2.4375|49.65 %|0.6237|
|B1|160|2.6786|2.2500|3.0000|52.45 %|0.6337|
|P1|159|2.7143|2.2500|3.0625|53.15 %|0.6291|
|P2|165|2.7143|2.2500|3.0625|53.15 %|0.6299|
|P3|164|2.7500|2.1667|3.1875|53.85 %|0.6254|

Every paired-bootstrap 95 % CI for ΔMAE versus B0 includes zero. P3 is
lowest on static cameras and B0 is lowest on moving cameras. Errors come
mostly from shared detector box jitter and missed detections rather than
ID switches. ID switches near the line cause 5–8 missed crossings per
method. On MOT17-04 one stationary person was counted five times by B0.
Without hysteresis the total error exceeds 100 %. Rankings change across
anti-jitter settings (descriptive sensitivity only). All methods recover
the GT dominant direction on 7/7 sequences, except P1 on MOT17-11.

16 counting tests passed, including exact reproduction of committed
counts. The existing 21 tests were not re-run because no existing file
changed. Each rendered video recomputes and asserts the table counts. See
the [report](results/counting/REPORT.md) and [videos](results/counting/videos).
