# YOLOX-X reference detector on MOT17 test (REPORT §16 A, §17)

- Detections + OSNet features: HaoChengOuYang's GitHub release `yolox-x-ablation-mot17`
  (zip sha256 `8b1d152c8e117d5af2e4807fdb49d3797e779ff8da97be614349d1fa62c8e182`).
  ByteTrack `bytetrack_ablation.pth.tar` (sha256 `26cb8d28...c48b1a`), official `yolox_x_ablation.py`
  (test_size 800x1440, conf 0.1, NMS 0.7, FP16, fused), boxes unclipped; OSNet FastEncoder FP16 + CUDA Graph
  (sha256 `48df972f...`), encode threshold 0.25. Same 2,659 test frames as §3 and §13.
- Checks (`check_yolox.py`): offsets, shapes, frame counts; alignment with our 11m 1280 cache is best at shift 0
  on all seven sequences. Converted with `conv_yolox.py`; our CMC warps (`runs/v2/cmc/MOT17/test`) are used.
- Rows (`run_prereg_a.py`), each run once: A1 (0.6 / 0.7) and A2 (0.45 / 0.55), B0 and B1′+CMC+refind;
  all other locks from `ch_mot17_yolo11m_960`. The same script ran B0 for `ch_mot17_yolo11m_1280`.
