# Final 11m detector on MOT20 train (REPORT §16 B, §17)

- Detections + OSNet features: junchengyou's GitHub release `exp-h-mot20-m1280-pt-caches`
  (four per-sequence npz files, sha256 as listed in the release). Weights sha256
  `5928ae237650794c48b2f3fcfb279032a22a7ccaaecd34f20f2652d09b9cd993`, PyTorch .pt, imgsz 1280, conf 0.1, iou 0.7,
  max_det 1000 (never reached; maximum 258 boxes per frame), OSNet FastEncoder FP16, encode threshold 0.25.
- Checks: `check_mot20.py` (structure), `gt_shift_mot20.py` (74–89% of boxes with conf >= 0.5 match MOT20 GT at
  IoU >= 0.5 at shift 0). Converted with `conv_mot20.py`; our CMC warps (`runs/v2/cmc/MOT20/all`) are used.
- Rows (`run_prereg_b.py`), each run once: B0 and B1′+CMC+refind with the `ch_mot17_yolo11m_960` locks.
