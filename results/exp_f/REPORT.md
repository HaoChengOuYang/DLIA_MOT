# Experiment F: YOLO FP16 (`half=True`) Accuracy & Speed Verification

**On RTX 4060 Laptop with PyTorch eager Ultralytics, `half=True` saves ~35–80 MiB VRAM with virtually identical accuracy (`+0.11` HOTA on `P3_fastcond`), but provides NO speedup over FP32 (27.79 vs 28.10 FPS) because eager batch-1 YOLO11s is launch-bound (~16.7 ms).**

## MOT17 `test` (2,659 frames) & matched FPS/VRAM (`global960`, `ch_mot17_yolo11s_960`, Exp C locked thresholds)

| Variant | Precision | FPS | Mean ms | P95 ms | YOLO ms | OSNet ms | Peak Alloc / Res MiB | MOT17 HOTA | MOT17 IDF1 | MOT17 MOTA | MOT17 IDSW |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `B0_yolo_fp32` | FP32 | **43.361** | **23.062** | **34.796** | **16.750** | 0.000 | 141.3 / 206.0 | 57.1628 | 67.8587 | 60.5825 | 274 |
| `B0_yolo_fp16` | FP16 | 42.863 | 23.330 | 36.075 | 17.093 | 0.000 | **105.9 / 126.0** | 57.1454 | 67.7110 | 60.7953 | 277 |
| `P3_fastcond_yolo_fp32` | FP32 | **28.099** | **35.588** | **49.936** | **16.378** | 9.598 | 283.1 / 612.0 | 57.3463 | 68.2195 | 60.8360 | **242** |
| `P3_fastcond_yolo_fp16` | FP16 | 27.791 | 35.983 | 50.628 | 16.742 | 9.664 | **247.2 / 542.0** | **57.4559** | 68.0547 | **60.8804** | 256 |

- **`fp16_safe`**: `true` (HOTA delta `−0.017` on `B0`, `+0.110` on `P3_fastcond`).
- **Takeaway**: Keep FP32 for eager PyTorch inference (slightly faster, zero deprecation warning), or use TensorRT/CUDA Graph if targeting further YOLO latency reduction beyond 16.4 ms. FP16 is useful only when tightening VRAM (~36 MiB allocated / ~70–80 MiB reserved saved).

See [mot17_metrics.csv](mot17_metrics.csv) and [performance/summary.csv](performance/summary.csv).
