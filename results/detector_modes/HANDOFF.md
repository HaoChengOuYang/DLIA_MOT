# Handoff · locked detector comparison (COMPLETED)

All handoff items are now complete: MOT17 TrackEval (2,659 frames), MOT20 TrackEval (8,931 frames), and the matched 6-arm MOT17 FPS and peak GPU memory benchmark (3 repeats × 240 frames = 720 frames/arm) have all finished and passed verification. Phase 5 remains paused.

See [REPORT.md](REPORT.md) for the full comparison, stage-level latency breakdown, and recommendation.

## Summary of outputs

- **Full report & recommendation**: [REPORT.md](REPORT.md)
- **MOT17**: [sequence_metrics.csv](MOT17/sequence_metrics.csv), [tracks.zip](MOT17/tracks.zip) (42 verified track files), [global960_cache_sha256.json](MOT17/global960_cache_sha256.json)
- **MOT20**: [sequence_metrics.csv](MOT20/sequence_metrics.csv), [tracks.zip](MOT20/tracks.zip) (24 verified track files), [global960_cache_sha256.json](MOT20/global960_cache_sha256.json)
- **Matched speed & VRAM**: [performance/summary.csv](performance/summary.csv) and 18 independent-process CSVs in [performance/](performance/)

## Quick combined overview

| Detector | Tracker | MOT17 HOTA | MOT17 MOTA | MOT17 IDSW | MOT20 HOTA | MOT20 MOTA | FPS | Mean ms | P95 ms | Peak Alloc MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `global640` | B0 | 45.9613 | 40.5129 | 697 | 17.8034 | 16.8637 | 20.167 | 49.586 | 63.839 | 99.71 |
| `global640` | P3 | 46.2820 | 40.6221 | 635 | 17.9453 | 16.8550 | 3.387 | 295.240 | 2031.387 | 672.69 |
| `global960` | B0 | 49.0884 | 45.4258 | 584 | 20.5171 | 19.7680 | 16.935 | 59.049 | 77.117 | 141.30 |
| `global960` | P3 | 49.0708 | **45.4424** | **548** | 20.4717 | 19.7695 | 3.699 | 270.351 | 1934.753 | 648.26 |
| `multiscale` | B0 | 49.2121 | 43.9177 | 607 | 21.4610 | 21.7042 | 11.213 | 89.186 | 105.965 | 141.20 |
| `multiscale` | P3 | **49.2459** | 43.7919 | 576 | **21.7115** | **21.7322** | 3.256 | 307.116 | 2022.825 | 636.01 |

**Recommendation**: Keep `multiscale` (640 + 960, NMS 0.55) for `P3` (best MOT17 HOTA and best MOT20 across all sequences, with only −12.0% FPS vs `global960 P3` because OSNet dominates); keep `global960` for `B0` or when MOT17 MOTA / speed is prioritized.

## Reproduction commands

```powershell
# MOT20 cache, replay, and TrackEval (already completed)
.venv/Scripts/python -u detector_modes.py cache --dataset MOT20
.venv/Scripts/python -u detector_modes.py replay --dataset MOT20
.venv/Scripts/python -u detector_modes.py evaluate --dataset MOT20

# Matched 6-arm MOT17 FPS and peak VRAM benchmark (already completed)
powershell -ExecutionPolicy Bypass -File run_detector_mode_benchmark.ps1
```
