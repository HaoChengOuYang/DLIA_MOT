# v2 tracker study: final results

Branch `opt/v2`. Design: `docs/superpowers/specs/2026-12-18-tracker-optimization-design.md`.
All numbers are TrackEval on the MOT17 half-val test split (2,659 frames, 50–100% of each of the
seven FRCNN sequences) unless stated otherwise. Every test configuration below was run exactly once
by `replay_v2.py final`; all settings were selected on the tune split (40–50%, 532 frames).

## 1. Setup

- **Detector (locked on tune, 2026-12-19):** `ch_mot17_yolo11m_960` (YOLO11m, CrowdHuman → MOT17
  0–40% + CrowdHuman, 960 px, `global960`), weights `5928ae23…`. Chosen among three CrowdHuman
  detectors by tune B0 HOTA at 0.25/0.25 with fps forced to 30
  ([detector_choice.json](ch_mot17_yolo11m_960/detector_choice.json)):

  | Detector | Tune detection F1 | Tune B0 HOTA |
  |---|---:|---:|
  | `v2_crowdhuman_mot17_960` (YOLO11s, one stage, classes 1/2/7) | 81.70 | 64.72 |
  | `ch_mot17_yolo11s_960` (YOLO11s, two stage) | 83.36 | 66.00 |
  | **`ch_mot17_yolo11m_960` (YOLO11m, two stage)** | **84.82** | **67.52** |

- **ReID:** frozen MSMT17 OSNet x1.0 (`48df972f…`), same as the locked study.
- **Parity:** with every v2 feature off and fps forced to 30, the v2 tracker reproduces the locked
  B0, B1, P1, P2 and P3 test tracks byte for byte (`replay_v2.py parity`).
- **Camera-motion compensation:** sparse optical flow at half resolution, similarity transform,
  0 fallbacks; fixed cameras (02/04/09) show < 0.32 px median motion ([cmc_output.txt](cmc_output.txt)).

## 2. Locked settings (tune only)

| Setting | 11m detector | Old 640 detector |
|---|---:|---:|
| `track_high_thresh` / `new_track_thresh` (F2, B0 grid) | 0.45 / 0.55 | 0.35 / 0.55 |
| τ_veto (99th pct. same-ID next-frame distance) | 0.339 | 0.342 |
| τ_refind (1st pct. different-ID distance) | 0.266 | 0.264 |
| Calibration pairs: same-ID / re-appearance / different-ID | 9,830 / 60 / 281,621 | 9,037 / 100 / 253,610 |
| Re-find radius ρ (box heights) | 2 | 1 |
| Interpolation cap G (frames) | 10 | 20 |

Lost-track buffer F1 = round(fps/30 × 30) frames (14 for MOT17-05, 25 for MOT17-13); re-find
lifetime 2 s, stage-1 lost age 1 s when re-find is on. Tune grids: `results/v2/<tag>/*_tune.csv`.

## 3. Main online table (11m detector)

| Row | What it adds | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Δ HOTA |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | ByteTrack + F1 + F2 | 58.29 | 56.81 | 60.90 | 68.71 | 62.58 | 228 | — |
| B1′ | + OSNet gated fusion + veto (F3) | 58.94 | 56.24 | 62.84 | 69.98 | 61.91 | 331 | +0.64 vs B0 |
| P1 | B1′ + motion states (no CMC) | 58.90 | 56.24 | 62.77 | 69.95 | 61.91 | 329 | −0.03 vs B1′ |
| B1′+CMC | B1′ + CMC | 59.71 | 56.52 | 64.16 | 71.57 | 62.28 | 295 | +0.78 vs B1′ |
| P1′ | B1′+CMC + motion states (PROP 1) | 59.76 | 56.53 | 64.25 | 71.61 | 62.27 | 294 | +0.05 vs B1′+CMC |
| P2 | B1′ + protected memory | 58.51 | 56.24 | 61.99 | 69.38 | 61.99 | 311 | −0.42 vs B1′ |
| B1′+refind | B1′ + appearance re-find | 59.99 | 56.49 | 64.78 | 72.57 | 62.22 | 293 | +1.05 vs B1′ |
| P2′ | P2 + re-find (PROP 2) | 59.30 | 56.42 | 63.41 | 71.52 | 62.18 | 272 | −0.69 vs B1′+refind |
| **B1′+CMC+refind** | CMC + re-find | **60.34** | 56.65 | **65.36** | **73.28** | 62.41 | 269 | **+2.05 vs B0** |
| P3′ | CMC + motion + protection + re-find | 59.49 | 56.69 | 63.53 | 71.57 | 62.31 | 274 | −0.86 vs B1′+CMC+refind |

Offline (interpolation of gaps ≤ G inside each track; not comparable with online rows):

| Row | HOTA | IDF1 | MOTA | IDSW | Δ HOTA vs online |
|---|---:|---:|---:|---:|---:|
| B0 + interp | 58.76 | 69.17 | 63.38 | 205 | +0.47 |
| P3′ + interp | 60.11 | 72.20 | 63.25 | 231 | +0.63 |

## 4. Old 640 detector (tracker gain on the locked study's detector)

| Row | HOTA | AssA | IDF1 | MOTA | IDSW |
|---|---:|---:|---:|---:|---:|
| Locked B0 (0.25/0.25, all sequences at 30 fps) | 45.96 | — | 53.52 | 40.51 | 697 |
| Locked P3 | 46.28 | — | 54.48 | 40.62 | 635 |
| v2 B0 (F1 + F2) | 47.89 | 50.57 | 57.16 | 45.76 | 389 |
| v2 P3′ | 49.46 | 54.16 | 59.93 | 45.05 | 440 |

## 5. MOT20 transfer (old 640 cache, old640 locks, no MOT20 tuning)

| Row | HOTA | AssA | IDF1 | MOTA | IDSW |
|---|---:|---:|---:|---:|---:|
| B0 | 17.40 | 22.33 | 21.63 | 16.58 | 3,262 |
| P3′ | 18.10 | 24.06 | 22.87 | 16.46 | 3,477 |

The 640 MOT17-only detector misses most MOT20 pedestrians (FN ≈ 923k), so these rows test transfer
of the tracker, not overall MOT20 performance. A MOT20 cache from the 11m detector was not built.

## 6. Diagnostics (11m detector)

**Static vs moving cameras** (static = 02/04/09, moving = 05/10/11/13; [camera_groups.csv](ch_mot17_yolo11m_960/camera_groups.csv)):

| Row | Static HOTA | Moving HOTA |
|---|---:|---:|
| B0 | 60.57 | 52.83 |
| B1′ | 61.34 | 53.15 |
| B1′+CMC | 61.13 | 56.38 |
| B1′+refind | 61.71 | 55.90 |
| B1′+CMC+refind | 61.60 | 57.42 |
| P3′ | 60.50 | 57.13 |

CMC's gain is almost entirely on moving cameras (+3.2 HOTA), as intended.

**Visibility-dip recovery** (96 GT events where visibility goes ≥ 0.7 → < 0.3 → ≥ 0.7; same ID kept,
[recovery.csv](ch_mot17_yolo11m_960/recovery/recovery.csv)): B0 43.8%, B1′ 45.8%, B1′+CMC 50.0%,
B1′+refind 58.3%, B1′+CMC+refind 59.4%, P3′ 52.1%. Old detector: B0 30.2% → P3′ 40.6%.

**Re-find audit** (GT ID at the last frame before loss vs at the re-find frame, IoU ≥ 0.5;
[refind_precision.json](ch_mot17_yolo11m_960/refind_precision.json)):

| Row | Re-finds | Same GT ID | Unresolved | Correct among resolved |
|---|---:|---:|---:|---:|
| B1′+refind | 157 | 48 | 81 | 63% |
| P2′ | 122 | 40 | 62 | 67% |
| B1′+CMC+refind | 95 | 23 | 51 | 52% |
| P3′ | 79 | 22 | 42 | 59% |
| P3′ (old 640) | 161 | 24 | 122 | 62% |

## 7. Findings

1. **What works on the strong detector:** OSNet with the appearance veto (+0.64 HOTA over B0), CMC
   (+0.78, concentrated on moving cameras) and appearance re-find (+1.05 on B1′, +0.63 on top of CMC).
   The best online row, B1′+CMC+refind, reaches **60.34 HOTA / 73.28 IDF1**, +2.05 HOTA and +4.57
   IDF1 over the tuned B0.
2. **PROP 1 (motion states)** adds ≈ 0 on the strong detector (−0.03 without CMC, +0.05 with CMC).
3. **PROP 2 (protected memory)** costs 0.4–0.9 HOTA on the strong detector in every pairing (P2 vs
   B1′, P2′ vs B1′+refind, P3′ vs B1′+CMC+refind). Its policy constants come from the locked study on
   the 640 detector and were not re-tuned.
4. **On the old 640 detector** the full method still helps: v2 P3′ is +1.57 HOTA over v2 B0 and +3.18
   over the locked P3; F1+F2 alone add +1.93 HOTA over the locked B0.
5. **Re-find is useful but imperfect:** among re-finds whose endpoints match GT, 52–67% keep the
   same person; the rest attach a different person.

## 8. Test exposure (disclosure)

- The MOT17 test half was viewed before this study's tuning (locked association study, PR #2).
- The three candidate detectors had already been evaluated on MOT17 test and MOT20 in a teammate's
  experiments (`codex/b0-b1-tracking`, Exp B–E); this study chose among them on tune only.
- Interpolation (`a4a2219`) and a re-find variant (from `4c595b6`) were also evaluated on MOT17
  test and MOT20 on that branch (commits `359eecb`, `0c73537`) before these final runs.
- Within this study each configuration above was run on test exactly once; locks are recorded per
  row in `results/v2/<tag>/<row>/locks_used.json`.

## 9. Reproduce

```powershell
.venv\Scripts\python.exe replay_v2.py parity
.venv\Scripts\python.exe replay_v2.py f2 --cache runs/v2/cache/ch_mot17_yolo11m_960/tune
.venv\Scripts\python.exe calibrate.py --cache runs/v2/cache/ch_mot17_yolo11m_960/tune
.venv\Scripts\python.exe replay_v2.py rho --cache runs/v2/cache/ch_mot17_yolo11m_960/tune
.venv\Scripts\python.exe replay_v2.py gap --cache runs/v2/cache/ch_mot17_yolo11m_960/tune
.venv\Scripts\python.exe replay_v2.py final --cache runs/v2/cache/ch_mot17_yolo11m_960/test --tag ch_mot17_yolo11m_960 --rows B0 B1p P1 B1p_CMC P1p P2 B1p_refind P2p B1p_CMC_refind P3p --offline
.venv\Scripts\python.exe replay_v2.py final --cache runs/v2/cache/old640/test --tag old640 --rows B0 P3p
.venv\Scripts\python.exe replay_v2.py mot20 --cache runs/v2/cache/mot20_640/all --locks-from old640
```

Per-run tracks, GT copies and TrackEval outputs stay local (`results/v2/<tag>/<row>/{tracks,trackers,gt,groups}`
are git-ignored); summaries, locks and per-row metrics are committed.

## 10. Tune-only diagnosis of PROP 1 and PROP 2 (after the final runs)

Run on the 11m **tune** split only, with the 11m locks; no further test runs
([tune_diagnosis.json](ch_mot17_yolo11m_960/tune_diagnosis.json),
scripts `tune_diagnosis.py` and `tune_protection_calibration.py` in the same folder).

| Tune row | HOTA | AssA | IDSW | Note |
|---|---:|---:|---:|---|
| B1′ | 68.29 | 76.77 | 59 | veto on |
| P1 | 68.19 | 76.55 | 59 | motion states, no CMC |
| B1′+CMC / P1′ | 68.62 / 68.62 | 77.19 / 77.19 | 50 / 50 | motion states change no outcome with CMC |
| P2 | 66.66 | 73.62 | 77 | protection with the veto: −1.63 |
| B1 (no veto) | 68.22 | 76.45 | 44 | |
| P2 (no veto) | 68.06 | 76.13 | 46 | protection without the veto: −0.16 |
| P2 / P2′ / P3′ with τ_veto re-calibrated on protected memory (0.380) | 67.52 / 67.75 / 67.98 | 75.19 / 75.63 / 75.76 | 64 / 58 / 56 | recovers about half of the loss |

- **PROP 1:** motion states are assigned often (≈ 2.8k stop, 5.1k move, 1.2k accel/decel/turn
  track-frames on tune), but with CMC the offsets never change an assignment (identical tune scores),
  and without CMC they cost 0.10 HOTA. With the 11m detector at 0.45/0.55, first-stage ambiguity
  that a ≤ 0.025·h shift could resolve is rare.
- **PROP 2:** on its own, protection costs little (−0.16). Most of the loss comes from its
  interaction with the appearance veto. Protected memory is staler (same-ID next-frame distance mean
  0.104 vs 0.093, 99th percentile 0.380 vs 0.319), so a veto calibrated on unprotected memory rejects
  2.0% of correct same-ID pairs instead of 0.7%. Protection also defers memory for 2.1k crowded
  track-frames, which removes those tracks from the veto and re-find. Re-calibrating τ_veto on the
  protected memory recovers about half of the loss; the protected rows stay below their unprotected
  counterparts on tune, so no further test run was made.

## 11. Can PROP 1 and PROP 2 be redesigned? Tune measurements

Before redesigning either mechanism, two quantities were measured on the 11m **tune** split from
GT-matched detections with CMC on ([tune_prop_measurements.json](ch_mot17_yolo11m_960/tune_prop_measurements.json),
script `tune_prop_measurements.py`). Redesign was conditional on these showing room for improvement.

**M1: where is a lost person?** At the frame a GT identity is detected again after a gap, the centre
error (in GT box heights) of four predictors: Kalman (as in ByteTrack), last box, motion-state
extrapolation (PROP 1), and "hold if stopped, else Kalman".

| Gap (frames) | Gaps | Kalman median | Last box median | Motion-state median | Within 2 h (all predictors) |
|---|---:|---:|---:|---:|---:|
| 1–5 | 226 | 0.07 | 0.07 | 0.07 | 100% |
| 6–15 | 40 | 0.13 | 0.14 | 0.13 | 100% |
| 16–30 | 6 | 0.25 | 0.40 | 0.29 | 100% |
| > 30 | 3 | 0.56–0.62 | 0.18–0.22 | 0.27–0.62 | 100% |

With the 11m detector, gaps are short (82% ≤ 5 frames, 9 of 275 longer than 15), every predictor
keeps the person inside the ρ = 2 re-find gate, and 33 of 40 identities entering a 6–15 frame gap are
still in the motion `warmup` state (fewer than seven consecutive detections). Lost-period position is
not a bottleneck, so a motion-state predictor for lost tracks has nothing to fix. **PROP 1: no redesign.**

**M2: who is the lost person?** Plain EMA memory vs P2-protected memory, per identity.

| Measure | Plain | Protected |
|---|---:|---:|
| Purity after overlap (cos to own clean prototype, overlap in last 10 frames) | 0.897 | **0.931** |
| Memory prefers another present person, after overlap | **4.3%** | 8.9% |
| Memory prefers another present person, no recent overlap | 0.9% | 0.6% |
| Reappearance after ≥ 5 frames: own closer than every nearby person (same 50 events) | 72% | 70% |
| Reappearance accepted at τ_refind (same 50 events) | 48% | 40% |
| Dual memory (min of the two distances), same 50 events | 72% / 48% | |

Protection does keep memory closer to the person's clean appearance, so overlap contamination is real.
But during and right after overlap the person's own detections are also contaminated, so stale clean
memory matches them worse (8.9% vs 4.3% confusion), and at reappearance the purer memory identifies
the person no better than plain memory. A dual-memory design (plain for the veto, protected for re-find)
would at best reproduce B1′+refind. **PROP 2: no redesign.**

Conclusion: with a strong detector, lost tracks are short and easy to localise, and appearance
contamination is better handled by fresh memory plus a calibrated veto than by freezing memory.

## 12. PROP 2 without the appearance veto (tune only)

Every ReID row was re-run on the **tune** split with and without the veto, on both detectors, with all
other locks unchanged ([tune_noveto.json](ch_mot17_yolo11m_960/tune_noveto.json), script `tune_noveto.py`).
Δ is the protected row minus its unprotected counterpart; "seq +" counts sequences where protection helped.

| Pair | 11m, veto on | 11m, veto off | Old 640, veto on | Old 640, veto off |
|---|---:|---:|---:|---:|
| P2 − B1′ | −1.63 (3/7) | −0.16 (1/7) | −0.19 (2/7) | −0.12 (3/7) |
| P2′ − B1′+refind | −1.62 (4/7) | −0.17 (2/7) | +0.02 (3/7) | +0.25 (4/7) |
| P3′ − B1′+CMC+refind | −1.58 (3/7) | −0.04 (2/7) | −0.25 (3/7) | −0.35 (2/7) |

- Removing the veto removes the large loss on the 11m detector, confirming the interaction in §10, but
  protection then has no consistent effect (−0.35 to +0.25 HOTA, at most 4 of 7 sequences improved on
  either detector). It does not meet the pre-agreed bar (≥ +0.3 HOTA on tune with most sequences
  improved), so no test run was made.
- Side finding: on the 11m tune split the veto itself does not help once CMC is on
  (B1′+CMC+refind 68.73 with the veto, 68.95 without; IDSW 49 → 28). On the old 640 detector the veto
  helps B1′+CMC by 0.12 and costs B1′+CMC+refind 0.06. The +0.22 is below the same bar; the main table
  keeps the pre-registered rows.

## 13. Same 11m weights at 1280 inference (tune gate, then test once)

Detections and OSNet features come from junchengyou's Exp H caches (release `exp-h-m1280-caches`,
OSNet FastEncoder FP16), converted to the v2 cache format. Our own CMC warps and all
`ch_mot17_yolo11m_960` locks are reused; nothing was re-selected at 1280
([README](ch_mot17_yolo11m_1280/README.md)). The 1280 choice was first made on tune in
junchengyou's pipeline (Exp H, +0.59).

| B1′+CMC+refind | 960 | 1280 | Δ | Sequences up |
|---|---:|---:|---:|---:|
| Tune HOTA ([tune_960_vs_1280.json](ch_mot17_yolo11m_1280/tune_960_vs_1280.json)) | 68.73 | 69.30 | +0.57 | 5/7 |
| Test HOTA, run once ([table.csv](ch_mot17_yolo11m_1280/table.csv)) | 60.34 | **61.42** | +1.07 | 5/7 |
| Test DetA / AssA | 56.65 / 65.36 | 57.52 / 66.27 | +0.87 / +0.91 | |
| Test IDF1 / MOTA / IDSW | 73.28 / 62.41 / 269 | 73.92 / 63.03 / 225 | | |

Test per sequence: 02 +2.08, 04 +0.97, 05 −0.88, 09 +3.48, 10 +1.60, 11 −2.23, 13 +3.28.
B0 also gains on tune (+0.48), so the gain comes from the input size rather than the FP16 features.
The cumulative chain is now 45.96 → 61.42 HOTA (+15.46): detector side +13.40 (F1/F2 +1.93,
11m +10.40, 1280 +1.07), association side +2.05.

## 14. PROP 1 as an IMM filter: selected on test, fails a pre-registered held-out check

junchengyou's `P1_C_imm_v2` (commit `f1a6a5c`, three-mode IMM with fixed constants) was locked by
its wins over B1_CMC on five **test** benchmarks. Its tune result did not meet the bar.

| Split | B1_CMC | +IMM | Δ HOTA |
|---|---:|---:|---:|
| Tune, old640 / 11m 960 | 60.70 / 68.69 | 60.51 / 68.79 | −0.19 / +0.10 |
| Test (selection set): old640, 11m 960, 11m 960 @15 fps, 11m 1280, MOT20 | | | +1.04, +1.51, +0.98, +1.15, +0.68 |
| **Held-out MOT17 first 40%** (2,125 frames, stage-1 CrowdHuman-only detector, code frozen at `f1a6a5c`) | 57.54 | 57.36 | **−0.18** (4/7 up) |

The held-out rule was agreed before the run: ≥ +0.3 HOTA and ≥ 4/7 sequences improved. It fails
(per sequence: 02 +0.64, 04 +0.11, 05 +0.09, 09 +0.85, 10 −1.85, 11 −0.28, 13 −0.81). The held-out
sequences are as long as test, so short tune windows do not explain the tune result. Selecting on test
overstated the gain by about 1.25 HOTA (mean test gain +1.07 against −0.18 held out). **PROP 1 remains a negative result.**

## 15. Other teammate experiments (junchengyou, for the report)

- **Error diagnosis (Exp I).** At 960, 52% of missed people are heavily occluded (visibility < 0.25);
  small people (< 60 px) are 5%. 59% of false positives have confidence ≥ 0.65.
- **OCM (Exp I).** Selected on tune: weight 0 (no OCM).
- **Small-person tile fusion.** HOTA −0.07 on MOT17 test and halves FPS; not adopted.
- **1280 fine-tuning (Exp N).** Tune +0.55 but test −1.20 against the un-fine-tuned 1280 pipeline.
  Tune frames follow the training frames (40–50% after 0–40%), so tune overrates detectors trained on
  those frames.
- **osnet_ain ReID (Exp M).** Tune metrics are identical to the last digit to osnet_x1_0, which is
  implausible if the features changed decisions; test 59.39, no gain. Treated as inconclusive.
- **Speed (idle GPU, RTX 4060 Laptop, representative clips).** MOT17, full image at 1280: PyTorch FP16
  20.5 FPS (P95 59 ms), TensorRT FP16 26.1 FPS (P95 45 ms); 544×960 TensorRT with async GPU cropping
  36.6 FPS. Device memory peak 1.8–2.7 GB (0.8–1.8 GB above the desktop baseline). On MOT20 the
  detector runs at 62 FPS but end-to-end speed is about 8.4 FPS: cropping, OSNet and tracking dominate.

## 16. Pre-registered runs (written before any result)

**A. YOLOX-X detections on MOT17 test.** ByteTrack's public `bytetrack_ablation` YOLOX-X weights
(CrowdHuman + MOT17 first half), its official ablation exp settings, confidence ≥ 0.1, person only;
OSNet FastEncoder FP16 at confidence ≥ 0.25; our CMC. The test frames are the same 2,659 frames as
§3 and §13. The weights saw frames 0–50%, which include our tune split, so nothing is tuned.
τ_veto 0.339, τ_refind 0.266 and rho 2 are kept in every row. Two threshold settings, each with
B0 and B1′+CMC+refind, every row run once and all four reported:

| Setting | track_high / new_track / low | Compared with | Question |
|---|---|---|---|
| A1 (primary for the literature) | 0.6 / 0.7 / 0.1, ByteTrack's published defaults | ByteTrack* 67.88 and BoT-SORT 69.11 (BoT-SORT paper) | How does our tracker compare with published trackers on the same detector? |
| A2 (primary for our own table) | 0.45 / 0.55 / 0.1, our 11m locks | §13, 11m at 1280 (B0 at 1280, run once as part of this registration; best row 61.42) | How much changes when only the detector changes? |

Neither setting is chosen after the results; A1 is quoted against the literature and A2 against §13.
Literature numbers use other evaluation setups and are only a reference. The YOLOX-X detector also has
25% more MOT17 training frames than ours (0–50% vs 0–40%); A2 measures that bundle, not model size alone.

**B. MOT20 with the final detector.** `ch_mot17_yolo11m_960` weights at imgsz 1280, conf 0.1,
iou 0.7, max_det 1000 (MOT20 often exceeds 300 people per frame; a capacity setting, not tuned),
all four MOT20 train sequences (8,931 frames). Locks are the 11m MOT17-tune locks; nothing is tuned
on MOT20. Rows, each run once: B0 and B1′+CMC+refind. §5 stays as the old-detector record.

**Timing.** This section was written on 2026-12-19 and committed on 2026-12-20, after both cache
releases (`yolox-x-ablation-mot17`, `exp-h-mot20-m1280-pt-caches`) were published but before they were
downloaded and before any row above was run.

## 17. Pre-registered runs: results (each row run once)

All seven rows of §16 were run once on 2026-12-20, after §16 was pushed (`4d9e6e5`). Both cache releases
were hash-checked against their release notes; frame alignment was checked against our 11m 1280 cache
(MOT17, best at shift 0 on all seven sequences) and against MOT20 ground truth (74–89% of boxes with
confidence ≥ 0.5 match a GT box at IoU ≥ 0.5). YOLOX-X boxes are left unclipped, as in ByteTrack's
official pipeline; MOT17 ground truth also extends past the image border. No MOT20 frame reached
300 boxes (maximum 258), so the max_det capacity setting changed nothing. All locks are the
`ch_mot17_yolo11m_960` tune locks (A1 overrides only track_high and new_track).

| Detector, split | Row | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Frag |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 11m @1280, MOT17 test | B0 | 59.40 | 57.54 | 62.01 | 70.28 | 63.30 | 195 | 504 |
| | B1′+CMC+refind (§13) | **61.42** | 57.52 | 66.27 | 73.92 | 63.03 | 225 | 600 |
| YOLOX-X, MOT17 test, A1 (0.6 / 0.7) | B0 | **67.80** | 66.46 | 69.75 | 79.39 | 77.80 | 213 | 437 |
| | B1′+CMC+refind | 67.04 | 66.07 | 68.58 | 79.06 | 77.02 | 314 | 577 |
| YOLOX-X, MOT17 test, A2 (0.45 / 0.55) | B0 | **67.37** | 66.37 | 69.04 | 78.70 | 77.19 | 292 | 541 |
| | B1′+CMC+refind | 66.50 | 65.75 | 67.89 | 78.24 | 76.20 | 390 | 690 |
| 11m @1280, MOT20 train (8,931 frames) | B0 | **49.73** | 53.97 | 46.10 | 63.55 | 68.78 | 3,212 | 10,808 |
| | B1′+CMC+refind | 49.60 | 53.84 | 46.00 | 63.47 | 68.40 | 4,277 | 12,255 |

Tables: [A1](yolox_x_ablation/A1/table.csv), [A2](yolox_x_ablation/A2/table.csv),
[11m 1280](ch_mot17_yolo11m_1280/table.csv), [MOT20](mot20_m1280/table.csv).

**Association gain (B1′+CMC+refind − B0), HOTA per sequence**

| Setting | 02 | 04 | 05 | 09 | 10 | 11 | 13 | All |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 11m @1280 | −0.76 | +0.67 | +3.14 | +4.21 | +2.83 | +6.07 | +10.46 | **+2.02** (6/7) |
| YOLOX-X A1 | −3.68 | −1.33 | −5.27 | +3.74 | +2.87 | −0.89 | +5.25 | **−0.76** (3/7) |
| YOLOX-X A2 | −3.17 | −1.68 | −5.07 | +3.39 | +3.18 | −1.39 | +5.36 | **−0.87** (3/7) |

MOT20 per sequence: 01 −0.76, 02 +0.00, 03 −1.22, 05 +0.50; all −0.12 (one of four up, 02 unchanged).

Findings:

1. **Our B0 reproduces the published ByteTrack number.** On the same YOLOX-X weights with ByteTrack's
   default thresholds, B0 reaches 67.80 HOTA against 67.88 reported for ByteTrack* in the BoT-SORT paper.
   The two setups differ in details, but the match indicates that our ByteTrack replay and TrackEval
   setup are sound.
2. **The detector dominates.** With the same thresholds (A2), changing only the detector moves B0 from 59.40 to 67.37 on MOT17 test
   (+7.97). On MOT20 the final detector moves B0 from 17.40 (§5, old 640 detector) to 49.73 (+32.32).
3. **The association gain does not transfer.** B1′+CMC+refind beats B0 by +2.02 on the detector it was
   tuned with, but loses 0.76 and 0.87 on YOLOX-X and 0.12 on MOT20. IDSW rises in all four settings
   (+30, +101, +98, +1,065). The YOLOX-X gains stay on MOT17-09, -10 and -13 (+2.9 to +5.4); the losses
   are on 02, 04, 05 and 11. The +2.05 association share in §13 therefore holds for the 11m detector
   only, and the conclusion of the study is that the association modules are detector-specific.
4. **Likely cause, not tested.** τ_veto, τ_refind and rho were calibrated on 11m tune features and
   boxes. A different detector changes box tightness, confidence and the ReID distance distribution, so
   the calibrated thresholds may no longer separate same and different identities. Testing this needs
   a clean YOLOX-X tune split; the public weights were trained on our tune frames, so we did not
   re-calibrate on test.
5. **Against the literature.** On YOLOX-X our full tracker (B1′+CMC+refind, A1: 67.04) is below ByteTrack* 67.88 and
   BoT-SORT 69.11; only B0 matches ByteTrack. Literature numbers come from other evaluation setups and
   are a reference only.
