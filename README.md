# DLIA Final Project — Multi-Object Detection and Tracking (MOT17)

*Occlusion-Aware Appearance Association for Robust Multi-Pedestrian Tracking and Movement Analysis*

## Final system

YOLO11m (trained on CrowdHuman and MOT17, 1280 px input) with a ByteTrack-style tracker, to which we add an
appearance veto, camera-motion compensation (CMC) and a re-find step for lost people. It is on the branch
`opt/v2`. Full results and limits: [results/v2/REPORT.md](results/v2/REPORT.md).

MOT17 `test` split (second half of each training video, 2,659 frames):

| System | HOTA | IDF1 | MOTA | ID switches |
|---|---:|---:|---:|---:|
| First baseline (YOLO11s 640 px, stock ByteTrack) | 45.96 | 53.52 | 40.51 | 697 |
| Final detector + tuned ByteTrack (`B0`) | 59.40 | 70.28 | 63.30 | 195 |
| **Final system (`B1p_CMC_refind`)** | **61.42** | **73.92** | **63.03** | **225** |

### Reproduce the result (no GPU and no MOT17 images needed)

The detections, appearance vectors, camera motion and labels are in two releases, so only the tracker and the
evaluation run. Use PowerShell, from an empty folder.

**1. Code and environment** (Python 3.12):

```powershell
git clone -b opt/v2 https://github.com/HaoChengOuYang/DLIA_MOT.git
cd DLIA_MOT
uv venv --python 3.12 .venv
uv pip install torch==2.14.1+cu126 torchvision==0.29.1+cu126 --index-url https://download.pytorch.org/whl/cu126
uv pip install -r requirements-b0.txt
```

**2. Data.** Download both files into the repository root and compare the SHA-256 values:

| File | Size | Contains | SHA-256 |
|---|---:|---|---|
| [v2_handoff.zip](https://github.com/HaoChengOuYang/DLIA_MOT/releases/download/v2-handoff/v2_handoff.zip) | 184 MB | MOT17 / MOT20 labels, camera motion | `8bc149cef7e0342aed78775c4c7d846497a929804bfcd7edd8b38d17f1dc6b9a` |
| [exp_h_m1280_caches.zip](https://github.com/HaoChengOuYang/DLIA_MOT/releases/download/exp-h-m1280-caches/exp_h_m1280_caches.zip) | 152 MB | YOLO11m detections at 1280 px, OSNet vectors | `3e47938b835340aa976d5c2c67c91c39a0eb5384c02a08b115340fdd1f1ce7be` |

```powershell
Get-FileHash v2_handoff.zip, exp_h_m1280_caches.zip
Expand-Archive v2_handoff.zip . -Force
Expand-Archive exp_h_m1280_caches.zip . -Force
.venv\Scripts\python.exe -c "import cache_v2 as c; c.convert_exp_h('test', 'runs/v2/cache/ch_mot17_yolo11m_1280/test')"
```

**3. Track and evaluate:**

```powershell
.venv\Scripts\python.exe replay_v2.py final --cache runs/v2/cache/ch_mot17_yolo11m_1280/test --tag my_run --locks-from ch_mot17_yolo11m_960 --rows B0 B1p_CMC_refind
```

The scores are written to `results/v2/my_run/table.csv` and must equal the last two rows of the table above
(also in [results/v2/ch_mot17_yolo11m_1280/table.csv](results/v2/ch_mot17_yolo11m_1280/table.csv)). The tracks are in
`results/v2/my_run/<row>/tracks/`. A run never overwrites an existing one, so use a new `--tag` each time.
`--locks-from` loads the tracker settings, which were chosen on the `tune` split only. Add `B1p` and `B1p_CMC` to
`--rows` for the module ablation.

### Draw a video

This needs the MOT17 images. Run `.venv\Scripts\python.exe prepare_mot17.py` **before** step 2, because it skips the
download (about 5.5 GB) when the label files already exist.

```powershell
.venv\Scripts\python.exe demo_counting.py --tracks results/v2/my_run/B1p_CMC_refind/tracks/MOT17-04-FRCNN.txt --images data/raw/MOT17/train/MOT17-04-FRCNN/img1 --first-image 526 --fps 30 --line 0,600,1920,600 --out out.mp4
```

`--first-image` is the first frame of the test half: 301 (MOT17-02), 526 (04), 419 (05), 263 (09), 328 (10),
451 (11), 376 (13).

### Detector weights and training

| | |
|---|---|
| Weights | [ch_mot17_yolo11m_960_best.pt](https://github.com/HaoChengOuYang/DLIA_MOT/releases/download/b0-b1-mot20-caches-weights/ch_mot17_yolo11m_960_best.pt) (41 MB); save as `runs/detect/ch_mot17_yolo11m_960/weights/best.pt` |
| SHA-256 | `5928ae237650794c48b2f3fcfb279032a22a7ccaaecd34f20f2652d09b9cd993` |
| Inference | `imgsz=1280, conf=0.1, iou=0.7, classes=[0], max_det=300` |
| Training code | `prepare_crowdhuman.py`, `train_exp_b.py` and `train_exp_e.py` on the branch [codex/b0-b1-tracking](https://github.com/HaoChengOuYang/DLIA_MOT/tree/codex/b0-b1-tracking) |

Training has two stages: CrowdHuman at 640 px for 15 epochs (batch 8), then MOT17 `train` plus the same number of
CrowdHuman images at 960 px for 20 epochs (batch 2). On that branch, after `prepare_mot17.py`:

```powershell
.venv\Scripts\python.exe prepare_crowdhuman.py
.venv\Scripts\python.exe train_exp_e.py all
```

The 1280 px detections in the release were made by `exp_h_acc.py` on the same branch.

### Main files

| File | Role |
|---|---|
| `tracker_v2.py` | final tracker: veto, CMC, re-find, and the two proposals (PROP 1, PROP 2) |
| `cmc.py` | camera motion from optical flow (needs images) |
| `calibrate.py` | veto and re-find distances from the `tune` split |
| `replay_v2.py` | runs tracker variants on saved detections and scores them with TrackEval |
| `cache_v2.py` | format of the saved detections |
| `counting.py`, `demo_counting.py` | line counting, movement direction, videos |
| `test_v2_*.py` | tests; run `.venv\Scripts\python.exe -m unittest discover -p "test_v2_*.py"` |

---

The sections below document the first system and the earlier experiments (YOLO11s at 640 px).

## Environment

- **GPU**: NVIDIA GeForce RTX 3080 Ti (12 GB)
- **Python**: 3.12 (`.venv`)
- **Frameworks**: PyTorch `2.14.1+cu126`, Ultralytics `8.4.236`

## Dataset & Split (`prepare_mot17.py`)

- **Dataset**: MOT17 (`train` sequences, `-FRCNN` version only to avoid 3x duplication across DPM/FRCNN/SDP)
- **Sequences (7)**: `MOT17-02`, `MOT17-04`, `MOT17-05`, `MOT17-09`, `MOT17-10`, `MOT17-11`, `MOT17-13` (5,316 frames total)
- **Split (half-val protocol + tuning split)**:
  - `train` (0–40%): 2,125 images, 45,794 person boxes
  - `tune` (40–50%): 532 images, 12,461 person boxes (used as YOLO validation split during training)
  - `test` (50–100%): 2,659 images, 54,039 person boxes (held-out val-half for final evaluation)

## C1 Controlled Comparison: Detector Fine-Tuning (`train_yolo11s.py`)

- **Model**: `yolo11s.pt`
- **Training Settings**: `imgsz=640`, `batch=16`, `epochs=30`, `patience=10`, `cos_lr=True`, `seed=42`, `deterministic=True`
- **Evaluation Split**: MOT17 `test` (50–100%, 2,659 images, 54,039 person instances), `classes=[0]` (`person`)

| Model | Precision | Recall | mAP50 | mAP50:95 |
|---|---:|---:|---:|---:|
| COCO-pretrained YOLO11s | 0.758 | 0.524 | 0.625 | 0.369 |
| MOT17 fine-tuned YOLO11s (`best.pt`) | **0.875** | **0.674** | **0.765** | **0.458** |

- Best weights: `runs/detect/mot17_yolo11s/weights/best.pt`
- Summary JSON: `runs/c1_detector_summary.json`

## Quick Start

```powershell
# 1. Prepare MOT17 dataset
.venv\Scripts\python.exe prepare_mot17.py

# 2. Run C1 evaluation & YOLO11s fine-tuning
.venv\Scripts\python.exe train_yolo11s.py
```

## B0 tracking with the existing fine-tuned detector

Run from the repository root on Windows with Python 3.12 and an NVIDIA GPU.
Skip the first three commands if the B0 environment is already installed.
The first run uses the existing MOT17 preparation helper to download MOT17.zip
and extract only the seven FRCNN training sequences. No retraining is needed.

```powershell
uv venv --python 3.12 .venv
uv pip install torch==2.14.1+cu126 torchvision==0.29.1+cu126 --index-url https://download.pytorch.org/whl/cu126
uv pip install -r requirements-b0.txt
.venv\Scripts\python.exe -m unittest -v test_b0
.venv\Scripts\python.exe run_b0.py --split tune --sequence MOT17-02-FRCNN
.venv\Scripts\python.exe run_b0.py --split test
.venv\Scripts\python.exe verify_b0.py runs/b0/test/all
.venv\Scripts\python.exe combine_b0.py runs/b0/test/all
```

The default device is GPU 0. Pass `--device cpu` for CPU inference.
The test split is the second half of each labeled training sequence, starting
at floor(N/2)+1. It is a local evaluation, not an official MOTChallenge submission.
YOLO11s uses person class 0, image size 640, confidence 0.10, NMS IoU 0.70.
The stock Ultralytics ByteTrack config uses score fusion, a 30-frame lost buffer
and no ReID. State resets per sequence. All frames including empty ones advance
the tracker. TrackEval applies MOT17 preprocessing to split-local GT and predictions.

Under `runs/b0/test/all`, see `config.json`, `metrics.csv` (percent scale),
`evaluation/B0` (native TrackEval tables), `trackers/B0/data` (MOT text),
`videos` (native frame rate), and `B0_MOT17.mp4` (30 fps playback copy).
The video overlay and detection JSONL cache retain source frame numbers.
GT and MOT result files start at frame 1 within each split.
Recompute metrics without inference using
`.venv\Scripts\python.exe eval_b0.py runs/b0/test/all`.

## B1 and paired comparison

Run the B0 commands first. B1 reads the B0 JSONL files and original images.
It never invokes the detector. The first run downloads the frozen
[OSNet x1.0 MSMT17 checkpoint](https://huggingface.co/kaiyangzhou/osnet/tree/a5c5cc037c24235cda3b21085b93ad77c9616224)
and checks SHA-256 before loading. The network definition under
`third_party/osnet` is from [deep-person-reid](https://github.com/KaiyangZhou/deep-person-reid/blob/master/torchreid/models/osnet.py)
with the original MIT license. Cite Zhou et al., *Omni-Scale Feature Learning
for Person Re-Identification*, ICCV 2019. This experiment uses MSMT17 rather
than the initially proposed Market-1501 training set.

```powershell
.venv\Scripts\python.exe -m unittest -v test_b0 test_b1
.venv\Scripts\python.exe run_b1.py --split tune
.venv\Scripts\python.exe run_b1.py --split test
.venv\Scripts\python.exe verify_b0.py runs/b1/test/all
.venv\Scripts\python.exe check_replay.py
.venv\Scripts\python.exe combine_b0.py runs/b1/test/all
.venv\Scripts\python.exe compare_b01.py
```

Use `--device cpu` for CPU inference. B1 tune uses the 60-frame B0 smoke
sequence. B1 test reads all seven B0 caches. Keep the defaults for reproduction.
For each high-score detection, resize its RGB crop to 256 × 128 (H × W),
apply ImageNet normalization, and L2-normalize the 512-dimensional descriptor.
Only the first assignment changes. For IoU ≥ 0.10 with valid features, use
`(1-w) * (1-IoU*score) + w * (1-cosine)/2` with fixed `--weight 0.25`.
Other pairs retain B0 costs. The second pass and unconfirmed-track matching
use stock ByteTrack. After matching, initialize new memories from the matched
crop or update with a normalized EMA, `--alpha 0.1` for the new descriptor.
Low-score detections do not write to memory. There is no occlusion gate or
adaptive motion adjustment.

The comparison script checks the per-sequence detection hashes and GT bytes.
See [paired results](results/b0_b1/comparison.csv) and [side-by-side video](results/b0_b1/B0_vs_B1.mp4)
with B0 on the left. Each method directory contains a full video, MOT tracks,
configuration, and TrackEval outputs. The seven native-rate clips and the
feature arrays are regenerated locally under `runs`. The source imagery comes
from [MOT17](https://motchallenge.net/data/MOT17/). IDs are local to each
method and sequence. Compare continuity within a panel, not numeric equality
across panels.

## PROP 1 — adaptive position prediction

Run after B0 and B1, including their tune smoke runs and compilations.
P1 reuses B0 detections and B1 descriptor arrays, verifies frame counts and
GT, and records input hashes. It does not run either neural network.

```powershell
.venv\Scripts\python.exe -m unittest -v test_b0 test_b1 test_motion
.venv\Scripts\python.exe run_p1.py
.venv\Scripts\python.exe run_p1.py --split test
.venv\Scripts\python.exe verify_b0.py runs/p1/test/all
.venv\Scripts\python.exe -c "from check_replay import check; check('P1'); check('B1', disable_motion=True)"
.venv\Scripts\python.exe eval_motion.py
.venv\Scripts\python.exe combine_b0.py runs/p1/test/all
.venv\Scripts\python.exe compare_p1.py
```

For frame t, the last seven consecutive matched centers through t−1 give
two three-frame average velocities. Speed is measured in median box heights
per frame. Stop requires speed below 0.005. Turn requires both speeds above
0.007 and a direction change above 35 degrees. Acceleration and deceleration
require a speed change exceeding both 0.004 and 25% of the earlier speed.
Two consecutive votes activate a correction. Other cases use constant velocity.
A missing match resets history. These image-plane states include camera motion.

During the first assignment only, shift a copy of the Kalman prediction by
60% of the difference between target velocity and KF velocity, capped at
2.5% of median box height. Stop targets zero, turn follows the recent direction,
and acceleration or braking extrapolates one velocity step without reversing.
The original filter handles measurement updates. Second-stage association and
appearance memory retain B1 behavior. Video labels show the state used before
matching. No state label is shown during warmup or after gaps.

See [three-way video](results/p1/B0_B1_P1.mp4), [P1 video](results/p1/P1_MOT17.mp4),
[TrackEval comparison](results/p1/comparison.csv) and [one-step analysis](results/p1/motion.csv).
The one-step analysis replays consecutive GT boxes with known identity and
identical KF history. It excludes warmup and evaluates against the next GT box.
The state groups are heuristic estimates, not annotated actions. These errors
do not measure end-to-end tracking or predict unseen abrupt changes.

## PROP 2 — selective appearance memory

Run after B0, B1 and P1. P2 inherits B1's constant-velocity KF, assignment
costs, thresholds and lost buffer. It reads B0 detections with B1 embeddings.
No P1 position corrections or new network inference are applied.

```powershell
.venv\Scripts\python.exe -m unittest -v test_b0 test_b1 test_motion test_p2
.venv\Scripts\python.exe run_p2.py
.venv\Scripts\python.exe run_p2.py --split test
.venv\Scripts\python.exe verify_b0.py runs/p2/test/all
.venv\Scripts\python.exe -c "from check_replay import check; check('P2'); check('B1', disable_protection=True)"
.venv\Scripts\python.exe combine_b0.py runs/p2/test/all
.venv\Scripts\python.exe compare_p2.py
.venv\Scripts\python.exe eval_recovery.py
```

For detections scoring at least 0.25, estimate risk by the largest IoU with
another such box. Overlap is symmetric and does not infer depth. Only after
assignment, update the normalized appearance vector using the following rule.

|Maximum IoU|Existing memory|No memory yet|
|---|---|---|
|Under 0.20|B1 EMA (0.10)|Initialize|
|0.20 to below 0.45|slow (0.05)|defer|
|0.45 or above|freeze (0)|defer|

Low-score and missing detections never write to memory. Tracks without a
template use the original spatial cost. Video labels show nonstandard writes.
The [four-way video](results/p2/B0_B1_P1_P2.mp4) shows B0 and B1 above P1
and P2. See [P2 video](results/p2/P2_MOT17.mp4), [paired metrics](results/p2/comparison.csv),
[memory counts](results/p2/config.json) and [visibility analysis](results/p2/recovery.csv).

The visibility analysis is a separate diagnostic. For each valid pedestrian
GT ID, take consecutive high-visibility anchors (visibility ≥ 0.70) with
an intervening value below 0.30 and no annotation gaps. Within each frame,
maximize summed IoU by one-to-one assignment to valid pedestrian GT, discarding
IoU below 0.50. Use the nearest match within five consecutive high-visibility
frames on each side, including the anchors. Count missing-before first, then
missing-after, then same or different ID. Percentages use all events.
These are heuristic visibility dips, which can include truncation or camera
motion. This diagnostic does not use TrackEval's temporal matching or
distractor preprocessing. Event frame numbers are split-local.

## P3 combined tracking

Run the previous four methods and their video compilations first. P3 uses
their fixed parameters without a new detector or embedding pass. Motion
correction affects only first-pass predicted boxes. IoU risk is computed
from current detections. Association reads the previous appearance memory.
The matched detection index then selects the P2 write rate. Finally, P1
records the matched center for the next frame. A label such as
`turn/freeze` shows both decisions. The `joint_actions` counter counts
track-frame decisions, not unique events.

```powershell
.venv\Scripts\python.exe -m unittest -v test_b0 test_b1 test_motion test_p2 test_p3
.venv\Scripts\python.exe run_p3.py
.venv\Scripts\python.exe run_p3.py --split test
.venv\Scripts\python.exe verify_b0.py runs/p3/test/all
.venv\Scripts\python.exe -c "from check_replay import check; [check(m, combined=True) for m in ('B1','P1','P2','P3')]"
.venv\Scripts\python.exe combine_b0.py runs/p3/test/all
.venv\Scripts\python.exe compare_p3.py
```

The [five-way video](results/p3/B0_B1_P1_P2_P3.mp4) shows B0, B1 and P1
across the top, with P2, P3 and combined TrackEval scores below.
See the [P3 video](results/p3/P3_MOT17.mp4), [paired comparisons](results/p3/comparison.csv)
and [analysis](results/p3/ANALYSIS.md). The script checks detections, GT,
sequence lengths, B1 settings, embedding hashes and the 96 previous event
outcomes before making the comparison video. The interaction column is
`(P3 - P2) - (P1 - B1)`, computed on the reported scale. For switch counts
negative is favorable, whereas for HOTA positive is favorable.

## Association study

The earlier runs stay unchanged. The following commands use the existing
test caches from B0 and B1 and the committed P3 input hashes. Run from
the repository root after installing the B0 requirements. The first two
commands prepare **all seven** tune slices, independent of the 60-frame
smoke test. Skip them if the full tune caches already exist.

```powershell
.venv\Scripts\python.exe run_b0.py --split tune
.venv\Scripts\python.exe run_b1.py --split tune --all-tune
.venv\Scripts\python.exe -m unittest discover
.venv\Scripts\python.exe optimize.py tune
.venv\Scripts\python.exe optimize.py test
.venv\Scripts\python.exe report_association.py
```

The tune command writes all ten B1 candidates and locks the one with the
highest combined TrackEval HOTA, breaking ties by IDF1 then fewer switches.
The test command uses the saved choice for B1, P1, P2 and P3. B0 always
uses stock ByteTrack. It also verifies the original B0 and B1 output rows.
Only the first association cost changes. P1 prediction, P2 memory policy,
lost buffers, low-score matching, detection order and OSNet weights stay fixed.

For valid appearance pairs with IoU at least 0.10, let S = 1 − IoU × score,
A = (1 − cosine)/2, and w be the candidate weight. Missing templates and
other pairs retain S. The original policy uses (1 − w)S + wA. The gated
variant uses that blend only for S ≤ 0.80. Centered uses S + w(A − 0.20)
and penalty uses S + w max(0, A − 0.20). The audit counts accepted
first-pass links whose original S exceeded 0.80, not unique people or
verified wrong matches. The B0 audit counters are unused.

See [results and limitations](results/association/REPORT.md), the
[tune grid](results/association/tune.csv), [test summary](results/association/test.csv)
and [per-sequence changes](results/association/changes.csv).

## Locked demos and MOT20 transfer

The [optimized MOT17 videos](results/association/videos) use the exact
MOT text files from the association study. The synchronized montage places
B0, B1 and P1 above P2, P3 and the score table. Labels are sequence-local
IDs. Trails use up to 24 observations. Output is 30 fps for playback only.
Rebuild from MOT17 images with `.venv\Scripts\python.exe demo_locked.py`.

Download the [MOT20 archive](https://motchallenge.net/data/MOT20/) and
extract the four labeled sequences under `data/raw/MOT20/train`.
Use the B0 environment, the committed detector and the same OSNet checkpoint
as B1. Run these commands in order from the repository root.

```powershell
.venv\Scripts\python.exe cache20.py
.venv\Scripts\python.exe track20.py
.venv\Scripts\python.exe evaluate20.py
.venv\Scripts\python.exe coverage20.py
```

For concurrent processing, start `track20.py --wait` while the cache is
being produced. Each 100-frame file is published only after writing finishes.
One tracker instance per sequence retains state across chunks, including
empty frames. All five workers check the same SHA-256 manifest. Start with
an empty `runs/mot20/cache` if inputs or models change. The default cache
command resumes completed chunks. No MOT20 frame is used for tuning.

The [MOT20 results](results/mot20) include TrackEval's MOT20 pedestrian
scores with preprocessing, sequence-level results, a cross-set table,
the shared input manifest and a ZIP of the five MOT outputs. To replay
evaluation from published tracks, unzip tracks.zip under
`runs/mot20/trackers` and run evaluate20.py with the dataset in place.
The manifest documents the inference inputs, not the source images.

## Phase 1 — line-crossing counting and movement direction

`counting.py` counts two-direction (IN / OUT) crossings of any virtual
line by the bounding-box bottom centre. It uses a hysteresis band,
consecutive-frame confirmation and a segment-extent check, with optional
box-height-relative bands and once-per-ID counting. The same rule counts
GT and every tracker. `MotionAnalyzer` labels each track with an
eight-way direction or STOP from its 0.5 s velocity. Lines were selected
from train-split GT only (`select_lines.py` → `configs/count_lines.json`).
Counting reads the committed locked MOT tracks and needs no GPU.

```powershell
.venv\Scripts\python.exe -m unittest -v test_counting
.venv\Scripts\python.exe select_lines.py
.venv\Scripts\python.exe eval_counting.py
.venv\Scripts\python.exe plot_counting.py
.venv\Scripts\python.exe demo_counting.py
# Custom lines on any MOT file. Crossing to the left of A->B is IN.
# --first-image is the 1-based image index for track frame 1.
.venv\Scripts\python.exe demo_counting.py --tracks results\association\P3\tracks\MOT17-04-FRCNN.txt `
    --images data\raw\MOT17\train\MOT17-04-FRCNN\img1 --first-image 526 --fps 30 `
    --line 0,600,1920,600 --line 960,1050,960,30 --out results\counting\videos\custom.mp4
```

`eval_counting.py` needs only `numpy` and `scipy`. `demo_counting.py`
also needs OpenCV and ffmpeg (imageio-ffmpeg or system). See the
[counting report](results/counting/REPORT.md), the
[per-line counts](results/counting/counts.csv), the
[summary](results/counting/summary.csv) and the
[videos](results/counting/videos).
