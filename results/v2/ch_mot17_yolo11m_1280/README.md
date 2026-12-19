# 11m detector at imgsz 1280 (inference only, same weights)

- Detections + OSNet features: junchengyou's Exp H caches, GitHub release `exp-h-m1280-caches`
  (zip sha256 `3e47938b835340aa976d5c2c67c91c39a0eb5384c02a08b115340fdd1f1ce7be`).
  Weights sha256 `5928ae237650794c48b2f3fcfb279032a22a7ccaaecd34f20f2652d09b9cd993` (locked 11m),
  conf 0.1, iou 0.7, max_det 300, OSNet FastEncoder FP16 + CUDA Graph, encode threshold 0.25.
  Converted to the v2 cache format; our own CMC warps (`runs/v2/cmc/MOT17/{tune,test}`) are used.
- Locks: all reused from `ch_mot17_yolo11m_960` (no re-selection at 1280).
- Tune gate (`tune_960_vs_1280.{py,json}`): B1′+CMC+refind 68.73 -> 69.30 HOTA (+0.57), 5/7 sequences up;
  passes the pre-agreed bar (>= +0.3 and most sequences improved).
- Test, run once (`table.csv`): 60.34 -> 61.42 HOTA (+1.07), IDF1 73.28 -> 73.92, IDSW 269 -> 225, 5/7 sequences up
  (MOT17-05 -0.88, MOT17-11 -2.23).
- Disclosure: the 1280 choice itself was first made on tune in junchengyou's pipeline (Exp H, +0.59).
