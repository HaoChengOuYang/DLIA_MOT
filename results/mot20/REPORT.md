# MOT20 transfer with locked MOT17 parameters

**Appearance protection transferred modestly. The combined model did not
retain its MOT17 lead.** P2 improved HOTA and IDF1 and reduced switches
versus B1 on each of the four MOT20 sequences. P1 alone did not improve
those aggregate measures. Differences are descriptive and small.

## Protocol

All 8,931 frames from the four labeled [MOT20 sequences](https://motchallenge.net/data/MOT20/)
were used solely for external evaluation. No official leaderboard submission,
fine-tuning or threshold search was performed. MOT17 results use the 2,659
held-out frames of the original time split. Both used the same YOLO11s
checkpoint, 640 input, confidence 0.10, NMS IoU 0.70, 300 detection cap,
stock ByteTrack settings and 30-frame buffer. B1 through P3 used the same
frozen OSNet x1.0 MSMT17 descriptors, 0.25 appearance weight, 0.80 spatial
gate and 0.10 EMA. P1/P3 used the existing motion policy. P2/P3 used the
existing 0.20/0.45 memory thresholds. Hashes matched for all 92 chunks
across all workers. The staged images matched the final extraction byte
for byte. TrackEval used the appropriate benchmark preprocessing for each set.

## Combined scores

|Method|MOT17 HOTA|MOT20 HOTA|MOT20 IDF1|MOT20 MOTA|IDSW|IDSW per 1,000 GT boxes|
|---|---:|---:|---:|---:|---:|---:|
|B0|45.9613|17.8034|22.2570|16.8637|4625|4.0763|
|B1|45.9161|17.8452|22.2995|16.8439|4597|4.0516|
|P1|46.1115|17.8312|22.2718|16.8448|4603|4.0569|
|P2|45.7802|17.9758|22.4864|16.8560|4479|3.9476|
|P3|46.2820|17.9453|22.4505|16.8550|4495|3.9617|

P3 gained 0.1001 HOTA and 0.1510 IDF1 points and saved 102 switches
relative to B1 on MOT20. Compared with P2, adding motion cost 0.0305 HOTA
and 0.0359 IDF1 points and added 16 switches. P3 gained HOTA over P2
only on 02. The interaction P3 − P2 − P1 + B1 changed from +0.3064
to −0.0165 HOTA points and from −12 to +10 switches between MOT17
and MOT20. Complementarity was not consistent across datasets.

## Coverage limits

P3 recall fell from 64.442% to 20.020% and precision rose from 73.997%
to 87.850%. The lower switch rate per GT box cannot be read as better
identity stability across sets because many people never receive tracks.
The trackers emit at most one active output per current detection. Across
1,134,614 valid GT boxes there were only 350,669 candidates, including
low scores. Summing the framewise minimum of candidates and GT bounds
recall at 30.91% even with perfect assignment. No frame reached 300
detections. On 05 the bound was 22.84% and P3 missed 567,497 boxes.
The fixed detector therefore limits transfer. These data cannot isolate
the effects of resolution, lighting, density, training domain or occlusion.

See [comparison](comparison.csv), [per-sequence scores](sequences.csv),
[coverage](coverage.csv), [settings](config.json) and [20 MOT files](tracks.zip).
