# Tracker Optimization (v2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development
> (recommended) or superpowers:executing-plans to implement this plan task by task. Steps
> use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the v2 pipeline. It covers:
- the relabelled and CrowdHuman detector training handoff;
- shared baseline fixes F1–F3;
- CMC (A) and lost-track re-find (B);
- calibration and tune-only selection;
- the run-once final test tables.

**Architecture:**
- **One configurable tracker, `TrackerV2`.** It extends the existing `ReIDTracker` in
  `run_b1.py`. Each table row is a `TrackerConfig`, and new behaviour hangs off Ultralytics
  8.4.237's hooks:
  - `_pre_first_associate`: CMC and the stage-1 lost-age filter;
  - `first_costs`: veto and P1 offset;
  - `_post_first_association`: re-find;
  - `update`: memory, P2 rate and last-box bookkeeping.
- **One cache format, used by everything downstream.** Every detector or embedding source
  is first converted to the v2 format: one NPZ per sequence plus `manifest.json`.
- **GPU jobs** (training, detector scoring, caching) are scripts with one command each,
  run by the RTX 3080 Ti teammate.
- **CPU jobs** (CMC cache, replays, selection, diagnostics) run locally.

**Tech stack:**
- Python 3.12
- ultralytics 8.4.237, the BYTETracker and YOLO11s already pinned in `requirements-b0.txt`
- OpenCV: LK flow and `estimateAffinePartial2D`
- NumPy and SciPy (`linear_sum_assignment`)
- trackeval 1.3.0
- unittest, which is the repo's test runner

**Spec:** `docs/superpowers/specs/2026-12-18-tracker-optimization-design.md` (copied from
`DL_2026/final_project/` in Task 0).

## Global Constraints

- **Split.** Per sequence, train is 0–40%, tune is 40–50% and test is 50–100%, using the
  -FRCNN copies only. Tune has 532 frames and test has 2,659.
- **Selection.** Every parameter is selected on tune only. Each final configuration runs on
  test exactly once; the code refuses to overwrite an existing final row.
- **Locked results.** Existing locked results under `results/` are never modified. New
  outputs go to `results/v2/` and `runs/v2/`.
- **Detector settings.**
  - Inference: confidence 0.10, NMS IoU 0.70, `max_det` 300, class 0, fusion NMS 0.55.
  - OSNet: frozen MSMT17 weights, encoding boxes with conf ≥ 0.25.
  - Training: YOLO11s from `yolo11s.pt`, imgsz 960, epochs 30, patience 10, `cos_lr`,
    seed 42, deterministic.
- **Tracker defaults from the locked study.** Gated ReID with weight 0.25 and α 0.10; P2
  policy IoU thresholds 0.20 and 0.45, with multiplier 0.5.
- **Frame-rate scaling.**
  - F1: `max_frames_lost = round(fps/30 × track_buffer)`, where `track_buffer` = 30.
  - Re-find lifetime: `round(2.0 × fps)`.
  - Stage-1 lost age when re-find is on: `round(1.0 × fps)`.
- **Distances.** All appearance thresholds are cosine distances `1 − cos`. B1's
  `(1 − cos)/2` is only the fused-cost term.
- **F2 grid.** `track_high_thresh` ∈ {0.25, 0.35, 0.45, 0.55}. `new_track_thresh` ∈
  {th, th + 0.1, th + 0.2}, capped at 0.75. Never below 0.25, because embeddings exist
  only for conf ≥ 0.25. Tie-break: HOTA, then IDF1, then −IDSW.
- **Other grids.** ρ ∈ {1, 2, 3}, selected with B1′+refind. G ∈ {10, 20}, selected with
  B0. Re-find height ratio 0.67–1.5, ambiguity margin 0.05.
- **Calibration.**
  - τ_veto is the 99th percentile of same-identity next-frame distances.
  - τ_refind is the 1st percentile of different-identity distances.
- **CMC.** Grayscale at half size; `goodFeaturesToTrack(maxCorners=1000,
  qualityLevel=0.01, minDistance=1, blockSize=3)`; pyramidal LK;
  `estimateAffinePartial2D(RANSAC)`; `MIN_INLIERS = 20`, falling back to identity. The
  first frame of every split is identity.
- **Ownership.** Code and CPU runs are ours. GPU runs belong to the 3080 Ti teammate. Push
  and PR only with the user's consent.

## Review Focus

1. **Frame 1 of a split has no previous frame.** CMC must give identity, and nothing should
   warp. Test: `test_v2_cmc.test_first_frame_identity`.
2. **Frames with zero detections or zero high-score detections.** Veto, re-find, P2 risk
   and calibration must not raise. Tests: `test_v2_refind.test_empty_frames` and
   `test_v2_tracker.test_empty_frame`.
3. **A re-found track must not reach stage 2 as Tracked and be marked lost.** Test:
   `test_v2_refind.test_refound_track_stays_tracked`.
4. **Low-texture or blank frames.** CMC must give a finite identity transform with an
   inlier count below `MIN_INLIERS`. Test: `test_v2_cmc.test_blank_frame_falls_back`.
5. **MOT17-05 at 14 fps and MOT17-13 at 25 fps.** Buffers must be the scaled integers 14
   and 25 (re-find 28 and 50), and motion thresholds must scale by 30/fps. Tests:
   `test_v2_tracker.test_fps_buffers` and `test_v2_motion.test_fps_scaling`.

---

## File Map

| File | Responsibility |
|---|---|
| `cache_v2.py` | v2 cache format: save, load and validate; converters from old 640 MOT17 and MOT20 caches |
| `prepare_v2.py` | MOT17 relabelling (classes 1, 2, 7) and CrowdHuman `fbox` conversion; dataset YAMLs |
| `train_v2.py` | GPU: train the `mot17` control and the `crowdhuman_mot17` main detector at 960 |
| `detector_v2.py` | GPU: TrackEval-consistent detector scoring, inference-mode selection and v2 caching |
| `cmc.py` | Affine estimation, CMC cache and the XYAH warp |
| `motion.py` (modify) | `Motion(fps)` threshold scaling and `Motion.warp(H)` |
| `tracker_v2.py` | `TrackerConfig`, `RefindConfig`, `TrackerV2`, and `VARIANTS` for the 9 rows |
| `calibrate.py` | Calibration pairs, τ_veto and τ_refind |
| `interpolate.py` | Offline linear gap filling |
| `replay_v2.py` | Run a variant over a cache, TrackEval, `parity`, the `f2`/`rho`/`gap` selection, `final` and `mot20` |
| `diagnostics_v2.py` | Re-find precision, fixed vs moving TrackEval, visibility events |
| `test_v2_*.py` | Unit tests, one file per module |
| `results/v2/HANDOFF.md` | Exact GPU commands and pass checks for the teammate |

---

### Task 0: Workspace, inputs and docs

**Files:** `docs/superpowers/specs/2026-12-18-tracker-optimization-design.md` and
`docs/superpowers/plans/2026-12-18-tracker-optimization-plan.md`, both copied in.

- [ ] **Step 1: Clone.** Clone outside OneDrive from the scratch clone, then point it at
  GitHub.

```powershell
git clone C:\Users\user\AppData\Local\Temp\claude\s\959714975725\scratchpad\repo_look C:\dev\DLIA_MOT
git -C C:\dev\DLIA_MOT remote set-url origin https://github.com/HaoChengOuYang/DLIA_MOT.git
git -C C:\dev\DLIA_MOT fetch origin
git -C C:\dev\DLIA_MOT switch -c opt/v2 origin/detector-modes-mot20-benchmark
```

- [ ] **Step 2: Create the environment.**

```powershell
uv venv --python 3.12 .venv
uv pip install torch==2.14.1+cu126 torchvision==0.29.1+cu126 --index-url https://download.pytorch.org/whl/cu126
uv pip install -r requirements-b0.txt
```

  Expected: `.venv\Scripts\python.exe -m unittest test_b0 test_b1 test_p2 test_p3 test_motion`
  passes.

- [ ] **Step 3: Get the MOT17 -FRCNN frames and GT.**
  - Run `.venv\Scripts\python.exe -c "from prepare_mot17 import download_and_extract_mot17 as d; from pathlib import Path; d(Path('data/raw'))"`.
  - Delete `data/raw/MOT17.zip` once all 7 `gt.txt` files exist.
- [ ] **Step 4: Get the old 640 caches from the teammate's shared drive.** Copy them to the
  same relative paths:
  - `runs/b0/{tune,test}/all/` (`detections/*.jsonl`, `gt/`, `lengths.json`, `config.json`);
  - `runs/b1/{tune,test}/all/` (`embeddings/*.npz`, `config.json`);
  - `runs/mot20/cache/*.npz` and `data/raw/MOT20/train/*/gt/gt.txt` plus `seqinfo.ini`.

  Verify: every JSONL and NPZ SHA-256 equals `detections_sha256` and `embeddings_sha256`
  in `results/association/{tune,test}_inputs.json`. MOT20 chunks must equal
  `results/mot20/cache_sha256.json`.
- [ ] **Step 5: Copy in the spec and plan, then commit.**

```bash
git add docs/superpowers
git commit -m "docs: add v2 optimization design and plan"
```

### Task 1: v2 cache format and converters

**Files:**
- Create: `cache_v2.py`
- Test: `test_v2_cache.py`

**Interfaces:**
- Produces:
  - `@dataclass SequenceData(name: str, fps: int, first: int, boxes: list[np.ndarray], feats: list[np.ndarray])`.
    - `boxes[i]` has shape `(k, 6)` and holds xyxy, conf and cls.
    - `feats[i]` has shape `(k, 512)`, with zero rows for conf < 0.25.
    - `first` is the source frame number of local frame 1.
  - `save_sequence(cache_dir: Path, seq: SequenceData) -> str` writes
    `{name}.npz` (`boxes`, `vectors`, `offsets`) and returns its SHA-256.
  - `write_manifest(cache_dir, seqs: dict[str, SequenceData], meta: dict) -> None`. The
    manifest holds `lengths`, `fps`, `first`, `sha256` and `meta`.
  - `load_split(cache_dir: Path) -> dict[str, SequenceData]` validates hashes, offsets,
    shapes and finiteness.
  - `convert_old_mot17(split: str, out: Path) -> Path` converts from `runs/b0|b1/{split}/all`.
  - `convert_old_mot20(out: Path) -> Path` converts from `runs/mot20/cache` chunks, using
    `cache20.LENGTHS`.
  - `seq_fps(seq_dir: Path) -> int` reads `frameRate` from `seqinfo.ini`.

- [ ] **Step 1: Write failing tests.**
  - `test_roundtrip`: save then load gives equal arrays, including a frame with 0 boxes.
  - `test_hash_mismatch_raises`: a corrupted NPZ raises `ValueError`.
  - `test_convert_old_mot17_matches_jsonl`: on `tune`, frame by frame,
    `boxes == np.float32(record["xyxy_conf_cls"])`; lengths sum to 532; fps of MOT17-05 is
    14.
- [ ] **Step 2:** Run `.venv\Scripts\python.exe -m unittest test_v2_cache -v`. Expected:
  FAIL (ImportError).
- [ ] **Step 3: Implement `cache_v2.py`.** Build the converters on the existing validation
  in `detector_modes.load_chunk` and `original17`.
- [ ] **Step 4: Run the tests.** Expected: PASS. Then convert the caches:

```powershell
.venv\Scripts\python.exe -c "import cache_v2 as c; from pathlib import Path; [c.convert_old_mot17(s, Path('runs/v2/cache/old640')/s) for s in ('tune','test')]; c.convert_old_mot20(Path('runs/v2/cache/mot20_640'))"
```

- [ ] **Step 5: Commit** with `git commit -m "feat(v2): single cache format and old-cache converters"`.

### Task 2: Relabelled MOT17 and CrowdHuman conversion, plus the training script (GPU handoff 1)

**Files:**
- Create: `prepare_v2.py`, `train_v2.py`, `results/v2/HANDOFF.md` (section 1)
- Test: `test_v2_prepare.py`

**Interfaces:**
- Produces:
  - `POSITIVE_CLASSES = {1, 2, 7}`
  - `load_gt_boxes_v2(gt_path: Path, img_w: int, img_h: int) -> dict[int, list[str]]`.
    YOLO lines; classes in `POSITIVE_CLASSES` regardless of the consider flag; same clipping
    and `> 1 px` rule as `prepare_mot17.load_gt_boxes`.
  - `convert_mot17_v2(train_dir: Path, out_dir: Path) -> None` writes
    `data/mot17_yolo_v2/{images,labels}/{train,tune,test}` with the same frame split as
    `prepare_mot17.convert_to_yolo`.
  - `crowdhuman_lines(record: dict, img_w: int, img_h: int) -> list[str]`. Uses `fbox`;
    skips `tag == "mask"` and `extra.ignore == 1`; clips to the image; drops boxes with
    width or height ≤ 1 px.
  - `convert_crowdhuman(odgt: Path, images: Path, out_dir: Path) -> int` gets image size via
    `PIL.Image.open(...).size` and returns the number of images.
  - `write_yamls(root: Path) -> dict[str, Path]` writes two YAMLs:
    - `mot17_v2.yaml` (train: MOT17 v2 train);
    - `crowdhuman_mot17.yaml` (train: [CrowdHuman train, MOT17 v2 train]).

    Both use val = MOT17 v2 tune.
  - `train_v2.py --data {mot17,crowdhuman_mot17}` trains with the Global Constraints
    settings and `batch=16`. Output is `runs/detect/v2_{data}_960`. It then writes
    `results/v2/detector/train_{data}.json` with the weights SHA-256 and best epoch.

- [ ] **Step 1: Write failing tests.**
  - `test_static_person_kept`: a class 7 row with flag 0 gives one line.
  - `test_distractor_dropped`: class 8 and class 12 rows give no lines.
  - `test_fbox_clipped`: an `fbox` starting at x = −10 with width 50 on a 100-px-wide image
    gives width 40/100.
  - `test_mask_and_ignore_dropped`.
- [ ] **Step 2:** Run `.venv\Scripts\python.exe -m unittest test_v2_prepare -v`. Expected:
  FAIL.
- [ ] **Step 3: Implement `prepare_v2.py` and `train_v2.py`.**
- [ ] **Step 4: Run the tests and a smoke run.**
  - Tests: expected PASS.
  - Smoke: `.venv\Scripts\python.exe prepare_v2.py mot17` creates 2,125 / 532 / 2,659
    images. Label counts must be ≥ the v1 counts (45,794 / 12,461 / 54,039).
- [ ] **Step 5: Write `results/v2/HANDOFF.md` section 1.** Give the teammate these
  commands:
  - download CrowdHuman `CrowdHuman_train01-03.zip` and `annotation_train.odgt` into
    `data/raw/CrowdHuman`;
  - `prepare_v2.py crowdhuman`;
  - `train_v2.py --data mot17`;
  - `train_v2.py --data crowdhuman_mot17`.

  Pass check: both `train_*.json` exist, and the shared drive receives both `best.pt` files.
- [ ] **Step 6: Commit and tell the user that handoff 1 is ready to send.** Commit with
  `git commit -m "feat(v2): relabelled MOT17, CrowdHuman fbox conversion, 960 training"`.

### Task 3: Detector scoring, mode selection and v2 caching (GPU handoff 2)

**Files:**
- Create: `detector_v2.py`, `results/v2/HANDOFF.md` (section 2)
- Test: `test_v2_detector.py`

**Interfaces:**
- Consumes:
  - `detector_strengthening.merge`, `windows` and `frames`;
  - `run_b1.Encoder`;
  - `cache_v2.save_sequence` and `write_manifest`.
- Produces:
  - `DISTRACTOR_CLASSES = {2, 7, 8, 12}`
  - `score_frame(gt_rows: np.ndarray, dets: np.ndarray, iou: float = 0.5) -> tuple[int, int, int]`
    returns `(tp, fp, ignored)`:
    - Hungarian on IoU between dets and all GT rows of the frame;
    - a pair counts only if IoU ≥ 0.5;
    - a match to `class 1 & flag 1` is a TP, a match to a distractor class is ignored, and
      an unmatched det is an FP;
    - positives are `class 1 & flag 1`.
  - `class WeightsDetector(weights: Path)`: same `variants(image, modes)` contract as
    `detector_strengthening.Detector`, for any checkpoint.
  - CLI:
    - `detector_v2.py score --weights W --split {tune,test} --modes ...` writes
      `results/v2/detector/score_{tag}_{split}.csv` (P, R, F1 at conf ≥ 0.25, ms).
    - `detector_v2.py select --weights W` picks the mode on tune by F1, then recall, then
      −ms, and writes `results/v2/detector/mode_locked.json`.
    - `detector_v2.py cache --weights W --mode M --split S --out DIR` writes a v2 cache. It
      encodes after fusion, so every kept box with conf ≥ 0.25 gets its own embedding.

- [ ] **Step 1: Write failing tests.**
  - `test_static_person_detection_ignored`: one det on a class 7 box gives `(0, 0, 1)`.
  - `test_tp_fp`: two dets, one on a class 1 box with flag 1 and one on empty space, give
    `(1, 1, 0)`.
  - `test_flag0_pedestrian_ignored_not_tp`: a det on a class 1 box with flag 0 gives
    `(0, 0, 1)`.
  - `test_empty_frame`: no dets and no GT give `(0, 0, 0)`.
- [ ] **Step 2:** Run `.venv\Scripts\python.exe -m unittest test_v2_detector -v`. Expected:
  FAIL.
- [ ] **Step 3: Implement.** In `score_frame`, a class 1 box with flag 0 is ignored, as in
  TrackEval's zero-marked handling.
- [ ] **Step 4: Run the tests.** Expected: PASS. Then run a local smoke test on the GTX
  1650: `detector_v2.py score --weights runs/detect/mot17_yolo11s/weights/best.pt --split tune --modes global640`
  completes.
- [ ] **Step 5: Write `HANDOFF.md` section 2** with these teammate commands:
  - `score` for the three detectors (old @640 and both new ones), on tune and test, modes
    global640 / global960 / multiscale;
  - `select` for the main detector;
  - `cache` of tune and test in the locked mode for the main detector to
    `runs/v2/cache/new/{tune,test}`.

  Pass check: `cache_v2.load_split` succeeds on both, and the frame totals are 532 and
  2,659. The folders come back over the shared drive.

  Optional, if GPU time allows: cache the control detector's test split at 960 to
  `runs/v2/cache/control/test`, for a B0-only tracking row.
- [ ] **Step 6: Commit** with `git commit -m "feat(v2): TrackEval-consistent detector scoring, mode lock, v2 caching"`.

### Task 4: `TrackerV2` core (F1, F3, P1, P2), with parity against the locked study

**Files:**
- Create: `tracker_v2.py`, `replay_v2.py` (`run`, `parity`)
- Test: `test_v2_tracker.py`

**Interfaces:**
- Consumes:
  - `run_b1.ReIDTracker`;
  - `motion.Motion`;
  - `run_p2.overlap_risk` and `update_policy`, plus `POLICY`;
  - `cache_v2.load_split`;
  - `eval_b0.evaluate`;
  - `run_b0.prepare_gt` and `bounds`.
- Produces:
  - `@dataclass RefindConfig(tau: float, rho: float, height_lo: float = 0.67, height_hi: float = 1.5, margin: float = 0.05, seconds: float = 2.0, stage1_seconds: float = 1.0)`
  - `@dataclass TrackerConfig`:
    - `track_high: float = 0.25`, `new_track: float = 0.25`, `fps: int = 30`
    - `reid: bool = True`, `weight: float = 0.25`, `alpha: float = 0.10`,
      `policy: str = "gated"`, `veto: float | None = None`
    - `cmc: bool = False`, `motion: bool = False`, `protection: bool = False`
    - `refind: RefindConfig | None = None`
  - `make_tracker(cfg: TrackerConfig) -> BYTETracker`. When `cfg.reid` is False it returns
    a plain `BYTETracker` with F1 applied; otherwise a `TrackerV2`.
  - `class TrackerV2(ReIDTracker)`:
    - attributes `features` (set per frame), `warp: np.ndarray | None` (set per frame),
      `refind_log: list[tuple[int, int]]` (frame, track ID), `counts: Counter`;
    - `first_costs`: the base, plus the veto (`1 − cos > veto` sets cost to 1.0, only where
      both the memory and the feature are non-zero), plus the P1 offset when `motion`;
    - `memory_rate` follows the P2 policy when `protection`.
  - `VARIANTS: dict[str, dict]`, mapping an ASCII row key to `TrackerConfig` overrides.
    `DISPLAY: dict[str, str]` gives the report names:

    | Key | Report name |
    |---|---|
    | `B0` | B0 |
    | `B1p` | B1′ |
    | `P1` | P1 |
    | `B1p_CMC` | B1′+CMC |
    | `P1p` | P1′ |
    | `P2` | P2 |
    | `B1p_refind` | B1′+refind |
    | `P2p` | P2′ |
    | `B1p_CMC_refind` | B1′+CMC+refind |
    | `P3p` | P3′ |

    Every key except B0 uses the locked veto. Veto and refind values are filled from
    `results/v2/{tag}/*_locked.json` and `calibration.json` at run time.
  - `replay_v2.run(cache_dir: Path, row: str, cfg: TrackerConfig, out: Path, split: str, cmc_dir: Path | None = None) -> dict`
    does the following:
    - sets `cfg.fps` per sequence from `SequenceData.fps`, except in `parity`;
    - when `cfg.cmc` is set, assigns `tracker.warp = H[i]` from `cmc_dir/{seq}.npz` before
      each `update`. The default `cmc_dir` is `runs/v2/cmc/MOT17/{split}`;
    - writes `out/tracks/{seq}.txt` (MOT format, local frames) and `out/refind.csv`;
    - copies the split-local GT into `out/gt`;
    - returns the TrackEval combined row, plus DetA, AssA and re-find count.
  - `replay_v2.py parity` checks the archived study. With `fps` forced to 30 and veto, CMC
    and refind off, B0, B1 (gated), P1, P2 and P3 on `old640/test` must reproduce
    `results/association/{B0,B1,P1,P2,P3}/tracks/*.txt` byte for byte.

- [ ] **Step 1: Write failing tests.**
  - `test_fps_buffers`: `make_tracker(TrackerConfig(fps=14)).max_frames_lost == 14`; at
    fps 25 it is 25.
  - `test_veto_blocks_dissimilar`: two tracks and two dets with crossed IoU. Without the
    veto, the IoU winner is chosen; with `veto=0.3` and orthogonal features, the pair is not
    matched.
  - `test_veto_none_equals_b1`: 50 random synthetic frames give identical outputs for
    `TrackerV2(veto=None)` and `ReIDTracker` with the gated policy.
  - `test_empty_frame`: a frame with 0 boxes and a `(0, 512)` feature array returns an
    empty output without raising.
- [ ] **Step 2:** Run `.venv\Scripts\python.exe -m unittest test_v2_tracker -v`. Expected:
  FAIL.
- [ ] **Step 3: Implement `tracker_v2.py`.**
  - Reuse `MotionTracker` and `ProtectedTracker` logic by composition: copy their
    `first_costs`, `update` and `memory_rate` bodies into flag-guarded branches, without
    subclassing both.
  - Set `max_frames_lost` after `super().__init__`.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Run parity.** `.venv\Scripts\python.exe replay_v2.py parity`. Expected:
  `PARITY OK B0 B1 P1 P2 P3`. Any mismatch is a bug to fix before going on.
- [ ] **Step 6: Commit** with `git commit -m "feat(v2): TrackerV2 with frame-rate buffers and appearance veto; parity with locked study"`.

### Task 5: CMC estimation, cache and XYAH warp

**Files:**
- Create: `cmc.py`
- Modify: `tracker_v2.py` (`_pre_first_associate`)
- Test: `test_v2_cmc.py`

**Interfaces:**
- Produces:
  - `MIN_INLIERS = 20`
  - `estimate(prev_gray: np.ndarray, gray: np.ndarray) -> tuple[np.ndarray, int]` returns a
    2×3 full-resolution transform and the inlier count. With fewer than `MIN_INLIERS`
    inliers it returns identity.
  - `warp_xyah(mean: np.ndarray, cov: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]`.
    Centre is `A c + t`; `vxy` is `A v`; `h` and `vh` are multiplied by `s = ‖A[:,0]‖`; `a`
    and `va` are unchanged; covariance is `J P Jᵀ`.
  - `cache_cmc(images_dir: Path, first: int, n: int, out: Path) -> None` writes
    `{seq}.npz` with `H` (n, 2, 3) and `inliers` (n,). `H[0]` is identity.
  - CLI: `cmc.py --dataset {MOT17,MOT20} --split {tune,test,all} --out runs/v2/cmc/...`
  - `TrackerV2._pre_first_associate`: when `cmc` and `self.warp` is set, apply `warp_xyah`
    to `strack_pool` and `unconfirmed`, and warp `last_box` and the motion histories.

- [ ] **Step 1: Write failing tests.**
  - `test_identity_warp`: identity H leaves `mean` and `cov` unchanged.
  - `test_translation`: `H = [[1,0,5],[0,1,-3]]` moves the centre by (5, −3), and velocity,
    a, h and cov are unchanged.
  - `test_scale`: scale 2 doubles h and vh, leaves a unchanged, and multiplies the h
    variance by 4.
  - `test_estimate_shift`: a textured random image and the same image shifted by (6, 4) px
    give `|t − (6, 4)| < 0.5`.
  - `test_blank_frame_falls_back`: a constant image gives identity and inliers < 20.
  - `test_first_frame_identity`: the cached `H[0]` is identity.
- [ ] **Step 2:** Run `.venv\Scripts\python.exe -m unittest test_v2_cmc -v`. Expected:
  FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests, then build the cache.**
  - Tests: expected PASS.
  - Build the MOT17 CMC cache for tune and test:
    `.venv\Scripts\python.exe cmc.py --dataset MOT17 --split tune --out runs/v2/cmc/MOT17/tune`
    (and again with `test`).
  - Check: on 02, 04 and 09, the median `|t|` is < 1 px and the median `|s − 1|` is < 0.002.
    Print a summary.
- [ ] **Step 5: Commit** with `git commit -m "feat(v2): sparse-flow CMC cache and XYAH warp in TrackerV2"`.

### Task 6: Frame-rate scaling and warp for the motion states

**Files:**
- Modify: `motion.py`
- Test: `test_v2_motion.py` (the existing `test_motion.py` must still pass)

**Interfaces:**
- Produces:
  - `Motion(fps: int = 30)`. With `k = 30 / fps`, the thresholds 0.005, 0.007 and 0.004
    and the 0.025 offset cap are multiplied by `k`. The window stays at 7 samples.
  - `Motion.warp(H: np.ndarray) -> None` maps the samples' (x, y) by `A·+t`, scales their
    heights and `self.height` by s, and multiplies `velocity` and `acceleration` by A.
- `TrackerV2` creates `Motion(fps=cfg.fps)`.

- [ ] **Step 1: Write failing tests.**
  - `test_fps_scaling`: at fps 15, a track moving at 0.006 h per frame is classified
    `stop`, because the threshold is now 0.010. At the default fps 30 it is not `stop`.
  - `test_default_unchanged`: `Motion()` gives the same states as before on the existing
    `test_motion` fixtures.
  - `test_warp_translation`: after `warp`, the samples shift by t, and `offset` is
    unchanged for a pure translation.
- [ ] **Step 2:** Run `.venv\Scripts\python.exe -m unittest test_v2_motion test_motion -v`.
  Expected: the new tests FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run the same command. Expected: all PASS. Then re-run
  `replay_v2.py parity`; expected `PARITY OK`, because fps is forced to 30.
- [ ] **Step 5: Commit** with `git commit -m "feat(v2): frame-rate-scaled motion states with CMC warp"`.

### Task 7: Re-find stage

**Files:**
- Modify: `tracker_v2.py` (`_post_first_association`, `_pre_first_associate` lost-age
  filter, `last_box` bookkeeping in `update`)
- Test: `test_v2_refind.py`

**Interfaces:**
- When `refind` is set:
  - `max_frames_lost = round(seconds × fps)`.
  - `_pre_first_associate` removes from `strack_pool`, in place, every Lost track with
    `frame_id − end_frame > round(stage1_seconds × fps)`.
- `self.last_box: dict[int, np.ndarray]` holds the (cx, cy, h) of the last detection each
  track was updated with. CMC warps it.
- `_post_first_association(strack_pool, detections, u_track, u_detection, activated, refind)`:
  - Candidates are Lost tracks in `self.lost_stracks` that have memory, crossed with
    `u_detection`.
  - Gates: cosine distance ≤ tau; centre distance ≤ ρ × last h; height ratio within
    [0.67, 1.5].
  - Ambiguity: drop a detection if its two best candidate distances differ by < 0.05.
  - Assignment: Hungarian on cosine distance, then `self._apply_match`. Append
    `(frame_id, tid)` to `refind_log`.
  - Remove matched dets from `u_detection`. Remove re-found tracks' `strack_pool` indices
    from `u_track`.

- [ ] **Step 1: Write failing tests.** Use a scripted 30-fps scenario: one person with
  feature e1 is visible in frames 1–10, missing in frames 11–25, and reappears in frame 26
  at +1.5 h with feature e1.
  - `test_refind_same_id`: with ρ = 2, the frame 26 output keeps the original ID, and
    `refind_log == [(26, id)]`.
  - `test_rho_gate`: with ρ = 1, frame 26 gets a new ID.
  - `test_appearance_gate`: if the reappearing feature is orthogonal, frame 26 gets a new
    ID.
  - `test_ambiguity`: two lost tracks have features at cosine distance 0.10 and 0.12 from
    the new detection, so no re-find happens.
  - `test_refound_track_stays_tracked`: after frame 26 the track is in `tracked_stracks`
    and not in `lost_stracks`.
  - `test_empty_frames`: frames with 0 detections during and after the gap do not raise.
  - `test_refind_none_equals_parent`: with `refind=None`, 50 synthetic frames give outputs
    identical to the same config without the hook.
- [ ] **Step 2:** Run `.venv\Scripts\python.exe -m unittest test_v2_refind -v`. Expected:
  FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run the tests and `replay_v2.py parity`. Expected: PASS and `PARITY OK`.
- [ ] **Step 5: Commit** with `git commit -m "feat(v2): gated appearance re-find for lost tracks"`.

### Task 8: Calibration of τ_veto and τ_refind

**Files:**
- Create: `calibrate.py`
- Test: `test_v2_calibrate.py`

**Interfaces:**
- Produces:
  - `gt_matches(seq: SequenceData, gt_by_frame: dict[int, np.ndarray]) -> list[dict[int, int]]`
    gives, per local frame, a mapping from detection index to GT ID. It uses Hungarian at
    IoU ≥ 0.5 against `class 1 & flag 1` GT, and keeps only detections with a non-zero
    feature.
  - `pairs(seq, matches, alpha=0.10) -> dict[str, np.ndarray]` with three arrays:
    - `veto_pos`: the identity's EMA memory up to t − 1 vs its feature at t, when matched
      at both t − 1 and t;
    - `refind_pos`: the same memory vs the feature at reappearance after ≥ 5 unmatched
      frames;
    - `neg`: each identity's current memory vs the features of the other matched
      identities in the same frame.
  - `thresholds(all_pairs) -> dict`. Keys: `tau_veto = percentile(veto_pos, 99)`,
    `tau_refind = percentile(neg, 1)`, the pair counts, and
    `refind_pos_accept = mean(refind_pos ≤ tau_refind)`.
  - CLI: `calibrate.py --cache runs/v2/cache/{tag}/tune` writes
    `results/v2/{tag}/calibration.json`.

- [ ] **Step 1: Write failing tests.**
  - `test_pairs_synthetic`: two identities with fixed features e1 and e2 over 10 frames
    give `veto_pos` all ≈ 0 and `neg` all ≈ `1 − e1·e2`.
  - `test_gap_pair`: identity 1 is absent in frames 4–9, so `len(refind_pos) == 1`.
  - `test_empty`: a frame without matches gives no pairs and does not raise.
- [ ] **Step 2:** Run `.venv\Scripts\python.exe -m unittest test_v2_calibrate -v`. Expected:
  FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run the tests (expected PASS), then
  `calibrate.py --cache runs/v2/cache/old640/tune`. It prints τ_veto, τ_refind and the
  counts.
- [ ] **Step 5: Commit** with `git commit -m "feat(v2): tune-only appearance threshold calibration"`.

### Task 9: Tune selection (F2, ρ, G) and interpolation

**Files:**
- Create: `interpolate.py`
- Modify: `replay_v2.py` (`f2`, `rho`, `gap`)
- Test: `test_v2_interpolate.py`

**Interfaces:**
- Produces:
  - `interpolate_rows(rows: np.ndarray, max_gap: int) -> np.ndarray`. Linearly fills
    missing frames inside each ID when the gap is ≤ `max_gap`. Filled rows take the lower
    score of the two endpoints. Output is sorted by (frame, id).
  - `interpolate_dir(src: Path, dst: Path, max_gap: int) -> None`
  - `replay_v2.py {f2,rho,gap} --cache runs/v2/cache/{tag}/tune` writes
    `results/v2/{tag}/{f2,rho,gap}_tune.csv` and `{f2,rho,gap}_locked.json`:
    - `f2` uses B0 over the F2 grid;
    - `rho` uses B1p_refind with the locked F2 and calibration;
    - `gap` uses B0 with the locked F2 plus interpolation over G.

- [ ] **Step 1: Write failing tests.**
  - `test_fill_gap`: ID 1 at frames 1 and 4 gets frames 2 and 3 linearly interpolated.
  - `test_gap_too_long`: with `max_gap=2`, frames 1 and 5 are not filled.
  - `test_ids_independent`: interleaved IDs are filled separately.
- [ ] **Step 2:** Run `.venv\Scripts\python.exe -m unittest test_v2_interpolate -v`.
  Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests, then the selection on old640.** Tests: expected PASS.
  Selection order: `f2`, then `calibrate`, then `rho`, then `gap`, all on
  `runs/v2/cache/old640/tune`. Each step prints `LOCK ...`.
- [ ] **Step 5: Commit** with `git commit -m "feat(v2): tune-only F2, rho and gap selection; offline interpolation"`.

### Task 10: Final run-once tables and diagnostics

**Files:**
- Modify: `replay_v2.py` (`final`, `mot20`)
- Create: `diagnostics_v2.py`
- Test: `test_v2_final.py`

**Interfaces:**
- Produces:
  - `replay_v2.py final --cache DIR --tag T --rows ROW...` runs each row on test into
    `results/v2/{T}/{row}/`. It raises `FileExistsError` if that folder already exists.
    It also writes `results/v2/{T}/table.csv`.
  - `--offline` adds `{row}_interp` for B0 and P3p, using the locked G.
  - `replay_v2.py mot20 --cache runs/v2/cache/mot20_640 --cmc runs/v2/cmc/MOT20` runs
    B0 and P3p with the MOT17-locked settings.
  - `diagnostics_v2.refind_precision(run_dir: Path, gt_root: Path) -> dict`. A re-find is
    correct when the GT ID matched to the track at its re-find frame equals the GT ID
    matched at its last frame before loss (Hungarian at IoU ≥ 0.5). Returns the total,
    correct and precision.
  - `diagnostics_v2.camera_groups(run_dir, lengths, row) -> list[dict]` runs TrackEval on
    STATIC {02, 04, 09} and MOVING {05, 10, 11, 13} in copies under
    `run_dir/groups/{static,moving}`.
  - `diagnostics_v2.visibility(tag_dir, rows)` calls
    `eval_recovery.main(methods=rows, out=tag_dir/"recovery", track_root=tag_dir)`.

- [ ] **Step 1: Write failing tests.**
  - `test_final_refuses_overwrite`: a second `final` with the same tag and row raises
    `FileExistsError`.
  - `test_refind_precision_synthetic`: a 2-person GT with one correct and one swapped
    re-find gives precision 0.5.
- [ ] **Step 2:** Run `.venv\Scripts\python.exe -m unittest test_v2_final -v`. Expected:
  FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests.** Expected: PASS. Then do a dry run on tune only:
  `final --cache runs/v2/cache/old640/tune --tag dry_tune --locks-from old640 --rows B0 B1p P3p` completes and
  the diagnostics run.
- [ ] **Step 5: Commit** with `git commit -m "feat(v2): run-once final tables and diagnostics"`.

### Task 11: Execute on the new detector, and the fallback

No new code. This is the run order once handoff 2 returns, and by 12/21 at the latest.

- [ ] **Step 1: Re-select on the new cache.** Run `calibrate`, `f2`, `rho` and `gap` on
  `runs/v2/cache/new/tune`, which writes the locks into `results/v2/new/`.
- [ ] **Step 2: Main table.** Run `final --cache runs/v2/cache/new/test --tag new --rows`
  with `B0 B1p P1 B1p_CMC P1p P2 B1p_refind P2p B1p_CMC_refind P3p`, plus `--offline`.
- [ ] **Step 3: Tracker gain on the old detector.** Run
  `final --cache runs/v2/cache/old640/test --tag old640 --rows B0 P3p`, using the locks
  selected on `old640/tune` in Task 9.
- [ ] **Step 4: MOT20.** Run `mot20`. The teammate builds the MOT20 CMC cache with
  `cmc.py --dataset MOT20 --split all`, because the MOT20 frames are on their machine.
- [ ] **Step 5: Diagnostics.** Run `refind_precision`, `camera_groups` and `visibility` for
  the `new` tag. Write `results/v2/REPORT.md` with the tables, locks, calibration counts
  and the test-exposure disclosure.
- [ ] **Step 6: Fallback.** If `runs/v2/cache/new` is missing at the end of 12/21, ask the
  teammate for a v2 cache of the PR #2 `multiscale` mode with the old weights. Use
  `detector_v2.py cache` with the old `best.pt` and `--mode multiscale`. Run Steps 1–5 with
  tag `ms_old`.
- [ ] **Step 7: Commit** with `git commit -m "results(v2): final MOT17/MOT20 tables and diagnostics"`. Ask the user
  before any push or PR.
