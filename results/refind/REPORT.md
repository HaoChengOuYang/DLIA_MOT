# Reattach lost pedestrian IDs

The control replays Experiment D's `P3_fastcond_cmc` with `sparseOptFlow` at downscale 4. The treatment uses the same cached `YOLO11s@960` detections, OSNet vectors, camera transforms, tracker settings and GT. No detector or ReID inference is run. The input manifest hashes the files consumed by both arms, and the control must reproduce every saved Experiment D track row.

The method adapts the gated appearance match from `opt/v2` commit `4c595b6`. It considers only high-confidence detections that would otherwise start a new track after ByteTrack's regular association steps. Candidates must already be lost for at least two missing frames and still within the native lost-track window. They must have usable appearance memory, be within 1.25 predicted box heights of the detection center, and meet the detection-to-predicted height ratio of 0.67–1.50. The new detection and lost track must be mutual nearest neighbors in cosine distance, with a 0.05 lead over alternative candidates on either side when present. An accepted candidate reactivates the original ID. No interpolation is applied.

The cosine-distance cutoff was selected on the 532-frame MOT17 tune split from 0.10, 0.15 and 0.20 using combined HOTA, with the stricter setting breaking ties. The lock was written before the 2,659-frame MOT17 test split and the 8,931 labeled MOT20 frames were evaluated.

| MOT17 tune cutoff | HOTA | AssA | IDF1 | IDSW |
| --- | ---: | ---: | ---: | ---: |
| Off | 67.7816 | 76.2238 | 81.8537 | 50 |
| 0.10 | 67.7816 | 76.2238 | 81.8537 | 50 |
| 0.15 | 67.7816 | 76.2238 | 81.8537 | 50 |
| **0.20** | **67.8308** | **76.3023** | **81.9823** | **49** |

## Held-out TrackEval

| Split | Recovery | HOTA | AssA | IDF1 | IDSW |
| --- | --- | ---: | ---: | ---: | ---: |
| MOT17 test | Off | 58.0271 | 61.0275 | 69.4719 | 195 |
| MOT17 test | 0.20 | 58.1632 | 61.4500 | 69.7247 | 191 |
| MOT20 | Off | 50.5128 | 46.3504 | 64.2907 | 3,057 |
| MOT20 | 0.20 | 50.6878 | 46.6318 | 64.6053 | 3,021 |

MOT17 test gained 0.1361 HOTA and 0.4225 AssA points with four fewer switches. MOT20 gained 0.1750 HOTA and 0.2814 AssA points with 36 fewer switches. Effects varied by sequence. MOT17-02 gained 0.5597 HOTA points, while MOT20-02 lost 0.0093. MOT17 test also gained 48 CLEAR false positives, with eight fewer misses. MOT20 had two fewer CLEAR false positives and 287 fewer misses.

## Recovery audit

At the last observed frame and the recovery frame, emitted track boxes are matched to valid pedestrian GT boxes one-to-one at IoU ≥ 0.50. Matching both endpoints to the same GT ID is a correct recovery. Two distinct GT IDs indicate a wrong-person attachment. An unmatched endpoint is unresolved. This audit measures reassignment after missing observations, which can result from occlusion or missed detection. GT endpoint visibility and the control IDs are retained for review. The MOT17 `source_frame` columns refer to original sequence frames, while the local frame columns refer to split-local coordinates.

| Split at cutoff 0.20 | Accepted | Same GT ID | Wrong GT ID | Unresolved |
| --- | ---: | ---: | ---: | ---: |
| MOT17 tune | 2 | 1 | 0 | 1 |
| MOT17 test | 12 | 3 | 1 | 8 |
| MOT20 | 81 | 39 | 17 | 25 |

- **MOT17-04-FRCNN, frame 775.** After 16 missing frames, track 59 reattached from GT 80 to GT 134. The cosine distance was 0.118, and the predicted center was 1.16 box heights away. Both GT endpoints had low visibility, 0.34 and 0.12.
- **MOT20-02, frame 710.** After 15 missing frames, track 209 reattached from GT 250 to GT 251. The cosine distance was 0.117, and the predicted center was 0.58 box heights away. The returned GT box's visibility was labeled 0.00. Both examples passed the appearance and geometry gates despite changing pedestrian identity in the endpoint audit.
- **MOT20-05** accounted for 8 of the 17 wrong-person attachments. Among all 56 MOT20 attachments with both endpoints matched, 17 went to a different GT ID. Aggregate association scores increased while wrong-person attachments remained frequent enough to keep the method experimental.

The audit is automatic and can be uncertain when boxes overlap or visibility is low. Unresolved cases are excluded from the 17-of-56 rate. Replays reproduce the prior control on all 18 sequence splits, all 165 manifest hashes were rechecked after replay, and 25 tracking and interpolation tests passed.

## Reproduce

Use the existing cached replays from [Experiment D](../exp_d/REPORT.md) and run `python eval_refind.py`. Local replays are written under `runs/refind`. The published files include the [tune lock](locked.json), [combined and per-sequence TrackEval scores](trackeval.csv), [per-recovery GT audit](refind_cases.csv), and [input hashes](inputs.csv).
