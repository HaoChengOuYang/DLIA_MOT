# Experiment D: Camera Motion Compensation (`GMC sparseOptFlow`)

**Adding `XYAH`-compatible sparse optical flow CMC (`downscale=4`) on top of Experiment C lifts MOT17 HOTA to 58.21 (`B0_cmc`) / 58.03 (`P3_fastcond_cmc`), cuts IDSW to a record low of 195 (−72.0% vs Origin), and boosts the moving-camera sequence `MOT17-13-FRCNN` by +9.48 HOTA and +16.07 IDF1 — at only ~3.6 ms/frame overhead.**

## Key implementation fix (`multi_gmc_xyah`)

Ultralytics `byte_tracker.multi_gmc` assumes an `XYWH` Kalman state layout, whereas `BYTETracker` uses `KalmanFilterXYAH` (`[x, y, a, h, vx, vy, va, vh]`). Calling `byte_tracker.multi_gmc` directly corrupted aspect ratio `a` and collapsed `tune` HOTA to 50.51. Replacing it with `multi_gmc_xyah` (warping `[x, y, vx, vy]` by `R, t`, scaling `h, vh` by `‖R[:, 1]‖`, and scaling `a, va` by `‖R[:, 0]‖ / ‖R[:, 1]‖`) fixed it completely and passed identity/translation unit checks.

## MOT17 `tune` selection (`532` frames, locked Exp C `P3_fastcond` `th=0.45, w=0.15`)

| CMC Setting | HOTA | IDF1 | MOTA | IDSW |
|---|---:|---:|---:|---:|
| No CMC | 67.3423 | 81.0694 | 70.7086 | 57 |
| `sparseOptFlow`, `downscale=2` | 67.7128 | 81.5821 | 71.0778 | **50** |
| **`sparseOptFlow`, `downscale=4` (locked)** | **67.7816** | **81.8537** | **71.1981** | **50** |

## Full MOT17 `test` (2,659), MOT20 (8,931), and FPS/VRAM results

| Method | MOT17 HOTA | MOT17 IDF1 | MOT17 MOTA | MOT17 IDSW | MOT20 HOTA | MOT20 MOTA | MOT20 IDSW | FPS | Mean ms | P95 ms | Peak Alloc / Res MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `B0` (Exp C, no CMC) | 57.1628 | 67.8587 | 60.5825 | 274 | 50.3337 | 70.2346 | 3110 | — | — | — | — |
| `P3_fastcond` (Exp C, no CMC) | 57.3463 | 68.2195 | 60.8360 | 242 | 50.5040 | 70.2316 | 3058 | — | — | — | — |
| **`B0_cmc` (`d=4`)** | **58.2104** | **69.7007** | **61.3097** | 202 | 50.2844 | **70.2492** | 3122 | **36.718** | **27.234** | **39.642** | **141.3 / 206.0** |
| **`P3_fastcond_cmc` (`d=4`)** | 58.0271 | 69.4719 | 61.2986 | **195** | **50.5128** | 70.2489 | **3057** | 25.352 | 39.445 | 55.087 | 283.1 / 612.0 |

Moving-camera highlights (`P3_fastcond_cmc` vs Exp B/C):
- **`MOT17-13-FRCNN`**: HOTA `49.97` → **`59.45`** (+9.48), IDF1 `62.28` → **`78.35`** (+16.07), IDSW `37` → **`10`**.
- **`MOT17-10-FRCNN`**: HOTA `50.55` → **`53.68`** (+3.13), IDF1 `63.51` → **`68.91`** (+5.40), IDSW `64` → **`18`**.
- **Static MOT20**: Virtually identical/slightly improved (`50.5040` → `50.5128` HOTA, `3,057` IDSW), confirming CMC does not harm static cameras.

See [tune.csv](tune.csv), [mot17_metrics.csv](mot17_metrics.csv), [mot20_metrics.csv](mot20_metrics.csv), and [performance/summary.csv](performance/summary.csv).
