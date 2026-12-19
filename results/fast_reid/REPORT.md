# Experiment A: OSNet FP16 + CUDA Graph and Conditional Extraction

**Eliminating dynamic-batch cuDNN recompilation and WDDM kernel-launch overhead accelerates locked `P3` by 2.84×–4.14× and cuts P95 frame latency by 14.3×–20.8× with virtually zero tracking loss.**

## Root cause of the 2.0 s P95 bottleneck

Profiling the baseline eager FP32 `Encoder` (`run_b1.py`) on RTX 4060 Laptop revealed two causes behind the 202–227 ms mean and 1.93–2.03 s P95 latency:

1. **Dynamic-shape cuDNN execution-plan recompilation**: OSNet processes a variable crop count each frame. Every unseen batch size triggered a ~2.2–3.5 s cuDNN benchmark/plan search spike.
2. **Kernel-launch & WDDM overhead**: OSNet x1.0 executes hundreds of small depthwise-separable layers; even without compilation spikes, eager PyTorch spent ~43 ms per frame launching tiny GPU kernels.

## Acceleration design (`fast_reid.py`)

- **A1 (`P3_fp16graph`)**: `FastEncoder` runs `osnet_x1_0` in FP16 with GPU-side BGR→RGB normalization and replays pre-captured `torch.cuda.CUDAGraph` instances for fixed batch buckets `(8, 16, 32)` sharing a single graph memory pool. Crops above 32 are processed in chunks of 32.
- **A2 (`P3_fastcond`)**: Adds `ConditionalCombinedTracker`, which skips OSNet crop extraction only when a high-confidence detection has a unique high-IoU match (`spatial <= 1 - clear_iou`), the matched track is active (`tracked_stracks`) with initialized appearance memory refreshed within `refresh_stride` frames, no other track/detection competes (`<= 0.9` IoU distance), and overlap risk is below `moderate_iou` (0.20).

## MOT17 tune grid (`532` frames, `multiscale`)

Across all 9 grid points (`clear_iou` ∈ {0.60, 0.70, 0.80} × `refresh_stride` ∈ {3, 5, 10}), MOT17 `tune` TrackEval scores matched the `fp16_graph` baseline identically (**61.2377 HOTA**, **72.7363 IDF1**, **59.4575 MOTA**, **217 IDSW**). The selection rule locked **`clear_iou = 0.60`, `refresh_stride = 10`**, skipping **23.79%** of eligible crops (2,958 / 12,435). See [tune.csv](tune.csv) and [locked.json](locked.json).

## Full comparison vs PR #2 baseline

Matched independent-process benchmarks on RTX 4060 Laptop (3 repeats × 240 timed frames = 720 frames/arm, 20-frame warmup, repeat 2 reversed) paired with full MOT17 `test` (2,659 frames) and MOT20 (8,931 frames) TrackEval scores:

| Mode | Variant | FPS | Speedup vs P3 | Mean ms | P95 ms | P95 Reduction | OSNet ms | Skip % | Peak Alloc / Res MiB | MOT17 HOTA | MOT17 MOTA | MOT17 IDSW | MOT20 HOTA | MOT20 MOTA |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `global640` | `P3` (baseline) | 3.387 | 1.00× | 295.24 | 2031.39 | 1.0× | 226.84 | 0.0% | 672.7 / 1262.0 | 46.2820 | 40.6221 | 635 | 17.9453 | 16.8550 |
| `global640` | `P3_fp16graph` (A1) | 13.576 | **4.01×** | 73.66 | 103.52 | 19.6× | 18.79 | 0.0% | 242.1 / 536.0 | **46.2828** | 40.6147 | **633** | — | — |
| `global640` | `P3_fastcond` (A2) | **14.036** | **4.14×** | **71.24** | **97.80** | **20.8×** | **15.39** | 25.13% | **242.1 / 536.0** | 46.2813 | 40.6073 | 635 | 17.9364 | 16.8497 |
| `global960` | `P3` (baseline) | 3.699 | 1.00× | 270.35 | 1934.75 | 1.0× | 205.71 | 0.0% | 648.3 / 2924.0 | 49.0708 | 45.4424 | 548 | 20.4717 | 19.7695 |
| `global960` | `P3_fp16graph` (A1) | 13.178 | **3.56×** | 75.89 | 103.26 | 18.7× | 19.19 | 0.0% | 283.1 / 612.0 | **49.0752** | **45.4572** | **547** | — | — |
| `global960` | `P3_fastcond` (A2) | **13.894** | **3.76×** | **71.97** | **94.71** | **20.4×** | **15.39** | 26.33% | **283.1 / 612.0** | 49.0633 | 45.4406 | 551 | 20.4442 | 19.7627 |
| `multiscale` | `P3` (baseline) | 3.256 | 1.00× | 307.12 | 2022.83 | 1.0× | 201.77 | 0.0% | 636.0 / 1268.0 | **49.2459** | **43.7919** | 576 | 21.7115 | **21.7322** |
| `multiscale` | `P3_fp16graph` (A1) | 8.958 | **2.75×** | 111.63 | 141.91 | 14.3× | 19.11 | 0.0% | 283.0 / 622.0 | **49.2459** | **43.7919** | 576 | — | — |
| `multiscale` | `P3_fastcond` (A2) | **9.240** | **2.84×** | **108.22** | **134.36** | **15.1×** | **15.47** | 25.88% | **283.0 / 622.0** | 49.2385 | 43.7771 | **575** | **21.7131** | 21.7231 |

*(Note: `Skip %` in the table is from the full 2,659-frame MOT17 `test` split; on MOT20, `P3_fastcond` skipped 31.20%, 30.82%, and 28.73% of eligible crops on `global640`, `global960`, and `multiscale` respectively. On 200 MOT20 sample frames, `FastEncoder` FP16 matched FP32 with mean cosine similarity 0.999864 and min 0.997972.)*

## Key takeaways

1. **OSNet is no longer the bottleneck**: Mean OSNet latency dropped from **201.8–226.8 ms** down to **18.8–19.2 ms** (A1) and **15.4–15.5 ms** (A2), eliminating the 2-second P95 spikes completely.
2. **VRAM dropped by more than half**: Peak allocated memory fell from **636–673 MiB** to **242–283 MiB**, and peak reserved memory dropped from **1,262–2,924 MiB** to **536–622 MiB**.
3. **Why `multiscale P3` caps at 9.24 FPS**: After shrinking OSNet to 15.5 ms, the two YOLO passes (69.7 ms) become **64.4%** of total frame time. This directly motivates **Experiment B** (single-pass `imgsz=960` detector retraining with CrowdHuman + MOT17): if a single 960 pass matches `multiscale` accuracy, `P3` will run near **~13.9 FPS** instead of **9.24 FPS**.

See [performance/summary.csv](performance/summary.csv), [mot17_metrics.csv](mot17_metrics.csv), and [mot20_metrics.csv](mot20_metrics.csv).
