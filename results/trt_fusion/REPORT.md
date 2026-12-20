# TensorRT FP16 full-image and small-person fusion

Both TensorRT arms use the Experiment E YOLO11m checkpoint and the locked P3 configuration from the PyTorch FP16 fusion study (`9ada8e3`). The fusion retains full-image detections and admits small boxes from the locked 2×2 grid (25% overlap, input size 768, confidence ≥0.45). Tile boxes must be shorter than 64 original-image pixels and survive the locked 0.50 duplicate IoU and 80% containment checks. There is no parameter selection in this run.

The two dynamic TensorRT 11.5 engines use FP16 mixed precision, batch one for full-image 1280 and batch four for tiles. The exported engines leave NMS outside the graph. The [input check](input_shapes.csv) confirms that all native image resolutions produce the same rectangular letterbox dimensions and batch size as PyTorch FP16. The [run protocol](protocol.json) records the checkpoint, fusion lock and engine hashes.

MOT17 test includes 2,659 frames and MOT20 includes 8,931 labeled frames. Small-person Recall uses the existing one-to-one detection match at IoU ≥0.50, with detection confidence ≥0.45. Pipeline timing includes JPEG decoding, detector inference, stitching and supplementation where applicable, OSNet, camera compensation and P3. The first 20 frames of each sequence are excluded from timing. TrackEval, writing and GT matching are outside the timed interval.

GPU memory is reported two ways. PyTorch's allocator peak excludes TensorRT-owned buffers. Device-wide use from `nvidia-smi` is sampled every 100 ms and includes other workloads on the GPU. These are single complete replays, with the PyTorch results taken from the earlier replay on the same RTX 4060 Laptop GPU. Performance differences can include changes in concurrent GPU load.

## TensorRT results

| Split | Mode | Small matches / GT | Small Recall | HOTA | IDF1 | MOTA | IDSW | Pipeline FPS | Torch allocated / reserved MiB | Device used peak MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MOT17 test | Full 1280 | 1,590 / 4,075 | 39.018% | 60.4235 | 72.3724 | 63.2952 | 153 | 21.38 | 245.0 / 540 | 7,180 |
| MOT17 test | Fusion | 1,604 / 4,075 | 39.362% | 60.3519 | 72.1827 | 63.2508 | 155 | 11.23 | 334.0 / 660 | 7,688 |
| MOT20 | Full 1280 | 18,403 / 53,234 | 34.570% | 50.2099 | 64.2288 | 69.4808 | 3,377 | 6.15 | 399.3 / 694 | 7,480 |
| MOT20 | Fusion | 18,460 / 53,234 | 34.677% | 50.2202 | 64.2358 | 69.4914 | 3,378 | 3.77 | 528.5 / 854 | 7,794 |

Fusion recovers 14 additional small boxes on MOT17 and 57 on MOT20, matching the net improvements from the PyTorch FP16 experiment. The HOTA changes from fusion are −0.0716 and +0.0103 respectively. End-to-end throughput fell in both runs, so full-image 1280 remains the preferred default for the measured pipeline.

## Accuracy differences versus PyTorch FP16

| Split | Mode | Δ small Recall (pp) | Δ HOTA | Δ IDF1 | Δ MOTA | Δ IDSW |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MOT17 test | Full 1280 | +0.0245 | −0.1993 | −0.5388 | −0.0056 | +3 |
| MOT17 test | Fusion | +0.0245 | −0.2006 | −0.5428 | −0.0167 | +3 |
| MOT20 | Full 1280 | −0.0038 | +0.0524 | +0.0324 | +0.0045 | −10 |
| MOT20 | Fusion | −0.0038 | +0.0537 | +0.0323 | +0.0049 | −11 |

Small-person Recall and MOTA closely track the PyTorch reference in all four comparisons. The largest tracking gap is a 0.5428-point IDF1 drop on MOT17 fusion. The reference and TensorRT aggregate counts are available in the published CSVs. Both engine hashes, all four frame counts and timing denominators, the sequence detection totals and all 28 backend deltas were checked.

## Reproduce

Run `python eval_trt_fusion.py` in the project CUDA environment. It reuses verified engines and completed sequence checkpoints under `runs/trt_fusion`. Run with `--export-only` to build engines separately. Full results are in [Recall and performance](recall_performance.csv), [TrackEval](trackeval.csv), [backend differences](parity.csv) and [sampled device memory](device_memory.csv).
