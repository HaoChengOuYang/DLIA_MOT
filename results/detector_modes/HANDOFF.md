# Handoff · locked detector comparison

MOT17 TrackEval is complete for all six combinations across the full 2,659-frame test split. MOT20 is partially processed. Matched FPS and peak GPU memory measurements for the three detector modes are pending. No jobs were active at handoff.

| Detector | Tracker | HOTA | IDF1 | MOTA | IDSW |
|---|---|---:|---:|---:|---:|
| 640 | B0 | 45.9613 | 53.5181 | 40.5129 | 697 |
| 640 | P3 | 46.2820 | 54.4755 | 40.6221 | 635 |
| 960 | B0 | 49.0884 | 58.1063 | 45.4258 | 584 |
| 960 | P3 | 49.0708 | 57.8637 | 45.4424 | 548 |
| 640 + 960 | B0 | 49.2121 | 58.1242 | 43.9177 | 607 |
| 640 + 960 | P3 | 49.2459 | 58.0233 | 43.7919 | 576 |

P3 at 960 has the highest MOTA and fewest switches. P3 with fusion has the highest HOTA. Make the final recommendation after comparing MOT20 and timing. The [MOT17 per-sequence table](MOT17/sequence_metrics.csv) and [42 verified track files](MOT17/tracks.zip) are ready. The replay reproduced the archived 640 tracks and metrics for both methods.

## Resume

The local checkout has 20 complete 100-frame 960 chunks for MOT20-02, covering source frames 1–2,000, under `runs/detector_modes/MOT20/960`. Both cache and replay logs reached frame 2,000. The other MOT20 sequences and final TrackEval are pending. The intermediate replay files use `.part` until a full sequence finishes.

Run from the repository with the CUDA environment, existing MOT20 frames, original 640 caches, split GT, and frozen YOLO and OSNet weights. The cache command checks and skips complete chunks. The replay command reconstructs each sequence from frame 1 to restore tracker state, using the validated 640 / 960 caches. The fused arm applies union NMS at 0.55 and carries each selected box's appearance vector. B0 and P3 retain the prior locked settings.

```powershell
.venv/Scripts/python -u detector_modes.py cache --dataset MOT20
.venv/Scripts/python -u detector_modes.py replay --dataset MOT20
.venv/Scripts/python -u detector_modes.py evaluate --dataset MOT20
```

For speed and memory, extend `benchmark_tracking.py` or build an equivalent independent-process benchmark. Use identical MOT17 input windows, warmup, hardware and frame order for all six runs. For the fused arm, execute both YOLO passes and NMS inside the measured interval. Time the full disk-to-tracks pipeline, synchronize CUDA at model boundaries, and report FPS, mean/P95 latency, and peak allocated/reserved GPU memory. Cache replay speeds and earlier detector-only timings cannot fill these cells. Add the comparison and recommendation to the existing PR when complete. Phase 5 remains paused.
