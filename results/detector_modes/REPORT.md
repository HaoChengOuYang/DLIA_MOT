# Locked detector mode comparison (MOT17, MOT20, and speed/VRAM)

**Keep `multiscale` (640 + 960, union NMS 0.55) for locked `P3` when accuracy and dense-crowd transfer matter; keep `global960` for `B0` or when MOT17 MOTA and lower detector latency are prioritized.** On `P3`, `multiscale` achieves the highest MOT17 HOTA (49.2459) and leads `global960` across every MOT20 sequence (+1.2398 HOTA, +1.8982 IDF1, +1.9627 MOTA combined). Because OSNet dominates `P3` frame time (66–77%), adding the second YOLO pass reduces `P3` throughput only modestly (3.256 vs 3.699 FPS). On `B0` without OSNet, `global960` preserves nearly all of the MOT17 HOTA gain (49.0884 vs 49.2121) at 16.935 FPS versus 11.213 FPS for `multiscale`.

## MOT17 combined scores (2,659 frames)

Evaluated on the held-out second half of all seven MOT17 FRCNN sequences with locked `B0` and `P3` settings.

| Detector | Tracker | HOTA | IDF1 | MOTA | IDSW | FP | FN | Frag |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `global640` | B0 | 45.9613 | 53.5181 | 40.5129 | 697 | 12186 | 19265 | 818 |
| `global640` | P3 | 46.2820 | 54.4755 | 40.6221 | 635 | 12238 | 19216 | 824 |
| `global960` | B0 | 49.0884 | 58.1063 | 45.4258 | 584 | 10858 | 18051 | 801 |
| `global960` | P3 | 49.0708 | 57.8637 | **45.4424** | **548** | 10886 | 18050 | **785** |
| `multiscale` | B0 | 49.2121 | **58.1242** | 43.9177 | 607 | 11746 | 17955 | 911 |
| `multiscale` | P3 | **49.2459** | 58.0233 | 43.7919 | 576 | 11791 | 18009 | 905 |

On MOT17, both `global960` and `multiscale` gain roughly +2.8 to +3.0 HOTA over `global640`. Compared with `global960 P3`, `multiscale P3` gains +0.1751 HOTA and +0.1596 IDF1, but adds +905 FP, +28 IDSW, and +120 Frag, reducing MOTA by 1.6505 points. See [MOT17 per-sequence metrics](MOT17/sequence_metrics.csv) and [42 verified tracks](MOT17/tracks.zip).

## MOT20 combined and per-sequence scores (8,931 frames)

External transfer evaluation across all four labeled MOT20 sequences using the same locked checkpoint, OSNet weights, and tracker settings.

| Detector | Tracker | HOTA | IDF1 | MOTA | IDSW | FP | FN | Frag |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `global640` | B0 | 17.8034 | 22.2570 | 16.8637 | 4625 | 31252 | 907399 | 11331 |
| `global640` | P3 | 17.9453 | 22.4505 | 16.8550 | 4495 | 31416 | 907464 | 11330 |
| `global960` | B0 | 20.5171 | 25.8712 | 19.7680 | 5365 | 49935 | 855024 | 14019 |
| `global960` | P3 | 20.4717 | 25.9476 | 19.7695 | 5202 | 49920 | 855184 | 13979 |
| `multiscale` | B0 | 21.4610 | 27.5083 | 21.7042 | 5782 | 52554 | 830019 | 14912 |
| `multiscale` | P3 | **21.7115** | **27.8458** | **21.7322** | 5598 | 52421 | **830018** | 14857 |

Per-sequence `P3` HOTA across MOT20:

| Sequence | Frames | `global640` P3 | `global960` P3 | `multiscale` P3 |
|---|---:|---:|---:|---:|
| MOT20-01 | 429 | 34.2339 | 33.6500 | **36.5879** |
| MOT20-02 | 2782 | 24.7051 | 27.2893 | **28.6631** |
| MOT20-03 | 2405 | 22.2307 | 26.8386 | **27.7302** |
| MOT20-05 | 3315 | 11.5527 | 12.6905 | **14.2871** |

Because MOT20 is heavily recall-limited, `multiscale P3` cuts missed detections (FN) by 77,446 versus `global640 P3` and by 25,166 versus `global960 P3` (increasing TP from 227,150 to 304,596). Higher raw IDSW counts on `global960` and `multiscale` reflect the larger number of tracked true positives rather than degraded association; within every detector mode, `P3` reduces IDSW relative to `B0`. Notably, on `MOT20-01` single-scale `global960 P3` dips below `global640 P3` (33.65 vs 34.23), while `multiscale P3` recovers to 36.59. See [MOT20 per-sequence metrics](MOT20/sequence_metrics.csv) and [24 verified tracks](MOT20/tracks.zip).

## Matched MOT17 speed and GPU memory

Measured on an NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, driver 591.86, PyTorch 2.14.1+cu126) using `run_detector_mode_benchmark.ps1` and `benchmark_tracking.py`. Protocol matches Phase 2 ([protocol](../performance/PROTOCOL.md)): each `(mode, method, repeat)` runs in a fresh independent Python process over identical windows of `MOT17-02-FRCNN`, `MOT17-04-FRCNN`, and `MOT17-05-FRCNN` (20-frame warmup + 80 timed frames per sequence = 240 frames/repeat; 3 repeats = 720 timed frames/arm, with repeat 2 run in reversed order). For `multiscale`, both YOLO passes (640 and 960) and union NMS at IoU 0.55 run inside the measured `YOLO+NMS` stage. CUDA is synchronized at the warmup boundary (before resetting peak memory stats) and at each model boundary.

| Detector | Tracker | FPS | Repeat range | Mean ms | Median ms | P95 ms | Decode ms | YOLO+NMS ms | NMS ms | OSNet ms | Tracking ms | Peak Alloc MiB | Peak Reserved MiB |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `global640` | B0 | **20.167** | 19.082–21.480 | 49.586 | 50.646 | 63.839 | 8.977 | 34.515 | 0.000 | 0.000 | 6.093 | **99.71** | **120.00** |
| `global640` | P3 | 3.387 | 2.814–3.845 | 295.240 | 139.391 | 2031.387 | 9.749 | 40.113 | 0.000 | 226.836 | 18.542 | 672.69 | 1262.00 |
| `global960` | B0 | 16.935 | 15.051–19.070 | 59.049 | 56.998 | 77.117 | 9.427 | 42.662 | 0.000 | 0.000 | 6.959 | 141.30 | 206.00 |
| `global960` | P3 | 3.699 | 3.405–3.979 | 270.351 | 131.393 | 1934.753 | 9.153 | 38.554 | 0.000 | 205.713 | 16.931 | 648.26 | 2924.00 |
| `multiscale` | B0 | 11.213 | 10.651–11.921 | 89.186 | 89.429 | 105.965 | 8.788 | 74.414 | 0.343 | 0.000 | 5.983 | 141.20 | 216.00 |
| `multiscale` | P3 | 3.256 | 3.073–3.399 | 307.116 | 171.098 | 2022.825 | 9.097 | 79.167 | 0.376 | 201.772 | 17.080 | 636.01 | 1268.00 |

Key observations:
- **OSNet dominates `P3` latency**: 201.8–226.8 ms mean (65.7–76.8% of total) with P95 ~1.93–2.03 s on dense frames, dwarfing the detector change. Union NMS takes only 0.34–0.38 ms.
- **Detector cost dominates `B0` latency**: `global960 B0` is 16.0% slower than `global640 B0` (16.94 vs 20.17 FPS), whereas `multiscale B0` is 44.4% slower than `global640 B0` and 33.8% slower than `global960 B0` (11.21 FPS).
- **Peak GPU memory**: Live peak allocated VRAM is well within 8 GB for all six arms (99.7–141.3 MiB for `B0`, 636.0–672.7 MiB for `P3`). `global960 P3` showed a higher PyTorch allocator reservation spike (2,924 MiB) than `multiscale P3` (1,268 MiB) despite similar live allocated memory (648.3 vs 636.0 MiB).

See [benchmark summary CSV](performance/summary.csv) and the 18 per-run CSVs in [performance/](performance/).

## Recommendation

1. **Primary (`P3`)**: Retain **`multiscale` (640 + 960, NMS 0.55)**. It provides the best MOT17 HOTA (49.2459) and substantially stronger MOT20 generalization (+1.24 HOTA, +1.96 MOTA over `global960`), at only a −12.0% FPS cost vs `global960 P3` (3.26 vs 3.70 FPS; +36.8 ms mean latency) and lower peak allocated/reserved VRAM.
2. **Speed-sensitive / `B0`-only**: Retain **`global960`**. It is 51.0% faster than `multiscale B0` (16.94 vs 11.21 FPS), achieves the highest MOT17 MOTA (45.43–45.44) and lowest MOT17 IDSW (548 for `P3`, 584 for `B0`), and stays within 0.12 HOTA of `multiscale B0` on MOT17.
3. **Future throughput work (out of scope here)**: Optimizing `P3` speed should target OSNet (~202–227 ms/frame) rather than the detector. Phase 5 remains paused.

## Verification

- **MOT20 960 cache**: All 92 chunks completed and validated (`load_chunk` + SHA-256) in [global960_cache_sha256.json](MOT20/global960_cache_sha256.json).
- **Exact 640 reproduction**: Both MOT17 and MOT20 replays matched the archived `global640` track files byte-for-byte for `B0` and `P3`, and TrackEval matched all archived `global640` metrics (`HOTA`, `IDF1`, `MOTA`, `IDSW`, `CLR_TP`, `CLR_FP`, `CLR_FN`, `Frag`) to exact `Decimal` equality.
- **Track archives**: `MOT17/tracks.zip` (42 files) and `MOT20/tracks.zip` (24 files) passed count and CRC (`testzip()`) verification.
- **Benchmark integrity**: `summarize_detector_modes.py` verified 240 rows per repeat, identical ordered `(repeat, sequence, frame)` across all 6 arms (720 unique per arm), identical `(repeat, sequence, frame, detections)` between `B0` and `P3` within every detector mode, and stage-sum consistency (with a 0.05 ms tolerance on `B0` because `benchmark_tracking.py` logs `osnet_ms=0` rather than `encoded - detected`; max observed gap across all 4,320 rows was 0.0016 ms).
