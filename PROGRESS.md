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

Next comparison: reuse the cached detections under runs/b0/test/all/detections
for B1. Select any association parameters on the separate tune split only.
