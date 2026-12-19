# Experiment C: Threshold Retuning on MOT17 `tune` for `ch_mot17_yolo11s_960`

**Retuning on MOT17 `tune` (532 frames, zero test/MOT20 leakage) lifted `track_high_thresh` from 0.25 to 0.45 and tuned `P3_fastcond` ReID weight to 0.15 — making `P3_fastcond` overtake `B0` on MOT17 and cutting IDSW to 242.**

## Locked parameters ([locked.json](locked.json))

- **`B0`**: `track_high_thresh = new_track_thresh = 0.45` (`tune` HOTA: 67.0704 vs 66.0033 at 0.25)
- **`P3_fastcond`**: `track_high_thresh = new_track_thresh = 0.45`, `weight = 0.15` (`tune` HOTA: 67.3423 vs 66.1669 at 0.25/0.25)

## Test & MOT20 comparison (`global960`, `ch_mot17_yolo11s_960`)

| Method | Thresholds | MOT17 HOTA | MOT17 IDF1 | MOT17 MOTA | MOT17 IDSW | MOT17 FP | MOT20 HOTA | MOT20 MOTA | MOT20 IDSW |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0` (Exp B) | `th=0.25` | 56.5273 | 66.1838 | 57.8920 | 413 | 8420 | 50.6982 | 72.3816 | 5040 |
| `P3_fastcond` (Exp B) | `th=0.25, w=0.25` | 56.2597 | 66.2419 | 58.2935 | 386 | 8360 | **51.5065** | **72.3762** | 4706 |
| **`B0` (Exp C)** | **`th=0.45`** | 57.1628 | 67.8587 | 60.5825 | 274 | 6274 | 50.3337 | 70.2346 | 3110 |
| **`P3_fastcond` (Exp C)** | **`th=0.45, w=0.15`** | **57.3463** | **68.2195** | **60.8360** | **242** | **6241** | 50.5040 | 70.2316 | **3058** |

## Takeaways
- **MOT17**: Huge win across every metric — `+1.09` HOTA, `+1.98` IDF1, `+2.54` MOTA, `−144` IDSW (−37%), and `−2,119` FP versus Exp B `P3_fastcond`. `P3_fastcond` now decisively beats retuned `B0` (+0.18 HOTA, +0.36 IDF1, +0.25 MOTA, −32 IDSW).
- **MOT20 trade-off**: Because MOT20 is densely crowded and recall-limited, raising `track_high_thresh` to 0.45 dropped ~47k TP (increasing FN from 261k to 308k) and cut MOT20 HOTA by −1.00 and MOTA by −2.14, while slashing FP nearly in half (47k → 26k) and IDSW by −35% (4,706 → 3,058). Use `th=0.45` for precision/MOT17-like scenes and `th=0.25` for ultra-dense crowd recall (MOT20).

See [tune.csv](tune.csv), [mot17_metrics.csv](mot17_metrics.csv), and [mot20_metrics.csv](mot20_metrics.csv).
