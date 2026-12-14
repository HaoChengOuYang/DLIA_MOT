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
