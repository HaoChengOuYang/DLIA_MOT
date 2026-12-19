# Phase 2 performance results

RTX 4060 Laptop, three repeats over the same 240 MOT17 frames per
method. Latencies are milliseconds and memory is peak allocated MiB.

| Method | FPS | Mean | P95 | Decode | YOLO | OSNet | Tracking | GPU MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 20.89 | 47.87 | 67.29 | 13.77 | 29.43 | 0 | 4.68 | 99.71 |
| B1 | 4.47 | 223.83 | 1675.88 | 8.10 | 30.58 | 173.40 | 11.75 | 672.69 |
| P1 | 4.31 | 232.01 | 1645.07 | 8.34 | 31.90 | 176.67 | 15.10 | 672.69 |
| P2 | 4.56 | 219.12 | 1639.49 | 8.31 | 30.38 | 170.62 | 9.81 | 672.69 |
| P3 | 4.62 | 216.38 | 1661.24 | 8.20 | 30.60 | 165.34 | 12.24 | 672.69 |

OSNet accounted for 76–78% of mean latency in the four ReID variants.
P3 had a median of 108.49 ms and a P95 of 1.66 s. The slowest P3 frames
spent most of their time in the OSNet stage, including crop preparation,
GPU inference and synchronization. This benchmark does not isolate the
cause of the long tail. Peak reserved memory was 120 MiB for B0 and
1,276 MiB for all four ReID variants.

Compared with B1, mean tracking time changed by +3.35 ms for P1,
−1.95 ms for P2 and +0.48 ms for P3. Each tracker can produce a
different number of active and lost tracks, so these differences are
whole-stage measurements. They do not measure isolated module cost.
The ReID repeat ranges overlap, so the small FPS differences do not
support a stable speed ranking among those variants.

P3 achieved 46.2820 HOTA and 635 ID switches on the full MOT17 test
split, versus 45.9613 HOTA and 697 switches for B0. Its measured FPS
was 4.62 versus 20.89 for B0 on the benchmark excerpts.

Run `run_benchmark.ps1` from the repository to regenerate all 15
frame-level CSVs, the [summary](summary.csv) and the [chart](accuracy_speed.png).
See the [protocol](PROTOCOL.md) for hardware, frame windows and timing boundaries.
