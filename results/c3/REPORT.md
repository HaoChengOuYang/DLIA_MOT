# C3 OSNet adaptation with locked P3

MOT17 projection adaptation slightly improved tune appearance retrieval,
while all four aggregate tracking metrics moved unfavorably on the
2,659 held-out test frames.

| P3 appearance encoder | HOTA ↑ | IDF1 ↑ | MOTA ↑ | ID switches ↓ |
|---|---:|---:|---:|---:|
| Frozen MSMT17 OSNet | 46.2820 | 54.4755 | 40.6221 | 635 |
| MOT17-adapted projection | 46.1631 | 54.2113 | 40.5518 | 639 |
| Adapted minus frozen | −0.1189 | −0.2642 | −0.0703 | +4 |

The adaptation used 2,312 train crops from 247 sequence-local identities.
The tune split contained 1,015 crops and 994 eligible retrieval queries.
The highest tune mAP occurred at epoch 2, rising from 90.72% to 91.17%.
Rank-1 at epoch 2 was 94.67% versus 94.57% frozen. Train cross-entropy
fell from 3.985 at epoch 1 to 0.964 at epoch 8, while tune mAP peaked
early. The training curves show both trends.

![OSNet projection training loss and tune retrieval through eight epochs](training_curves.png)

During the test replay the frozen P3 tracks matched the archived P3
tracks row for row. All 49,432 valid frozen encodings passed parity against
the existing cache. The minimum cosine similarity was 0.99999970 and
both arms used identical detection rows and available appearance crops.

MOT17-05 accounted for the largest sequence loss, down 3.6046 HOTA and
6.9640 IDF1 points with eight extra switches. MOT17-04 and MOT17-10
each saved two switches. Tune retrieval uses sampled valid GT crops,
while test tracking depends on detector crops, spatial gating, temporal
assignment and appearance memory. A small retrieval gain did not yield
better tracking in this split. This experiment evaluates a projection-only
adaptation recipe on one temporal split. The frozen OSNet configuration
remains the stronger measured P3 variant on the chosen MOT17 metrics.

See the [protocol and reproduction commands](PROTOCOL.md),
[epoch CSV](training.csv), [combined scores](test.csv),
[paired sequence results](changes.csv), [input manifest](test_manifest.json)
and [selected projection](osnet_fc_mot17.pt).
