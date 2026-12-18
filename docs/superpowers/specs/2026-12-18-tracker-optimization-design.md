# Optimization design: detector retrain, baseline fixes, PROP 1 + CMC, PROP 2 re-find

Date: 2026-12-18 · Final presentation: 2026-12-24 · Repo: `HaoChengOuYang/DLIA_MOT`
Builds on branch `codex/b0-b1-tracking` (PR #1) and `detector-modes-mot20-benchmark` (PR #2).

## 1. Intent

Two goals, in this order of importance for the report:

1. **Make PROP 1 and PROP 2 defensible.** Each proposal must come with a controlled
   comparison that isolates its own contribution and explains when and why it helps.
2. **Raise the overall MOT17 score.**

Why now: the locked results show that the proposals barely matter. P3 beats B0 by
+0.32 HOTA at 640, and at 960 P3 ties B0 (49.07 vs 49.09). The code review found two
reasons:

- **PROP 1 works in image coordinates.** Camera motion corrupts its motion states, and
  P1 is flat on moving-camera sequences.
- **PROP 2's protected memory is almost never used where it matters.** Appearance only
  enters association when the predicted box already overlaps the detection
  (IoU ≥ 0.1, fused only when IoU cost ≤ 0.8). A track that drifted during occlusion
  cannot be recovered by appearance.

## 2. Goals, non-goals, anti-goals

**Goals**
- Retrain the detector with CrowdHuman and MOT17 train (0–40%).
- Apply baseline fixes that every method shares.
- A: add camera-motion compensation (CMC), used by a separate control and by PROP 1.
- B: add an appearance-led re-find stage for lost tracks that uses PROP 2's protected memory.
- Produce a full ablation on the final detector.

**Non-goals**
- Speed optimization. P3 runs at about 3–5 FPS; we report it and do not fix it.
- Further ReID fine-tuning. C3 is closed.
- New datasets for tracking evaluation beyond MOT17 and MOT20.

**Anti-goals.** Any of these makes the work a failure even if scores go up:
- Selecting any parameter on the test half.
- Reporting a gain whose source is not isolated by a control. For example, crediting
  CMC's gain to PROP 1.
- Mixing the offline result (interpolation) into the online comparison table.
- Overwriting the existing locked results. New runs go to new folders.

## 3. Constraints

- **Split is fixed.** Per sequence, 0–40% train, 40–50% tune, 50–100% test. Only the
  -FRCNN copy is used.
- **Tune-only selection.** Every new parameter is chosen on tune, and test runs once per
  final configuration. The report must disclose that test scores of earlier variants
  were seen before the association study.
- **Short tune segments.** Tune has only 53–105 frames per sequence, so gaps longer than
  about 30 frames are rarely observable there. Long-horizon parameters are fixed a priori,
  not tuned.
- **Hardware.**
  - Teammates: RTX 3080 Ti and RTX 4060 Laptop, used for detector training and caching.
  - User: GTX 1650 4 GB, enough for CPU replay and small jobs.
- **Existing infrastructure to reuse.**
  - Cached detections (JSONL) and OSNet embeddings (NPZ), replayed on CPU (`run_p1.py`
    `run_cached`).
  - TrackEval wrapper `eval_b0.py`.
  - The C3 tune retrieval set: 1,015 GT crops and 994 queries (`train_c3.py`,
    `evaluate_c3.py`).
  - Parity tests: with a feature disabled, the run must reproduce the parent method's
    MOT rows exactly.

### Ownership *(decided 2026-12-18)*

- **Code changes: the user (with Claude).** This covers:
  - every script change: label conversion, CrowdHuman conversion, F1–F3, CMC, re-find,
    interpolation, evaluation and tests;
  - the CPU replays and tune selections.
- **GPU runs: the RTX 3080 Ti teammate.** This covers:
  - both detector trainings (main and control);
  - inference-mode selection on tune;
  - re-caching tune and test detections and OSNet embeddings with the new detector.
- **Handoff, in both directions.**
  - We deliver each GPU job as a script with a single documented PowerShell command, plus
    a pass/fail check, so the teammate only needs to run it.
  - The teammate returns caches (detection JSONL, embedding NPZ, `config.json` with hashes)
    through a shared drive, not git. The video and cache files are too large for the repo.
- **Local data.** The user needs the MOT17 -FRCNN tune and test frames locally for the CMC
  cache (CPU). Store them outside OneDrive. MOT20 frames are needed only for the MOT20 CMC
  cache.

## 4. Approaches considered

| Area | Option | Decision |
|---|---|---|
| More detector training data | Enlarge the train fraction (e.g. to 50%) | **Rejected.** Same 7 scenes, little new diversity. Loses the clean tune split. Invalidates every locked result. |
| | Add CrowdHuman, keep the split | **Chosen.** Crowded and occluded pedestrians target the main bottleneck (low-visibility GT matched only 37%). ByteTrack's half-val ablations use CrowdHuman + MOT17 first half. |
| | Inference-only multiscale (PR #2) | **Kept as fallback** if the new detector is not ready in time. |
| Tracker improvement | Parameter tuning only | **Rejected as the main line.** It is not "our method". Shared threshold tuning is still done as a baseline fix. |
| | A (CMC + PROP 1) and B (re-find + PROP 2) | **Chosen.** Each one fixes the identified failure of one proposal. |
| CMC credit | Fold CMC into PROP 1 | **Rejected.** It cannot answer "what does CMC alone give?". |
| | CMC as its own control (B1′+CMC), P1′ adds motion on top | **Chosen** by the user, 2026-12-18. |

## 5. Design

### 5.1 Detector retrain (D)

- **Training data.** CrowdHuman train, plus MOT17 train split (0–40%, -FRCNN). Validate on
  MOT17 tune.
- **CrowdHuman boxes.**
  - Use **full-body boxes (`fbox`)**, not visible boxes. MOT17 GT annotates full extent,
    including occluded parts.
  - Drop boxes tagged `mask` or with `extra.ignore = 1`.
- **MOT17 labels: change from current `prepare_mot17.py`.**
  - Positives: class 1 (pedestrian), class 2 (person on vehicle) and class 7 (static
    person), regardless of the consider flag.
  - Today classes 2 and 7 are treated as background, which punishes the detector for
    finding visually identical people. TrackEval's MOT17 preprocessing already ignores
    predictions matched to classes 2, 7, 8 and 12, so this costs nothing in evaluation.
  - Classes 8 (distractor) and 12 (reflection) stay unlabeled, as now.
- **Training resolution: imgsz 960** instead of 640. 960 inference alone gave about +3
  HOTA. Same YOLO11s, seed 42.
- **Inference mode.** Re-select among 640, 960 and 640+960 on tune, using the
  `detector_strengthening.py` candidate-F1 protocol with the new weights.
- **Detector-side evaluation rule** *(my call, after builder check)*:
  - Use the TrackEval-consistent rule for **both** the old and the new detector.
  - Positives are class-1 boxes with consider flag 1.
  - A detection that matches a class 2, 7, 8 or 12 box at IoU ≥ 0.5 is ignored: neither
    TP nor FP.
  - Why: the old protocol counts those detections as false positives and would penalise
    exactly the relabelling change.
  - The old detector is re-scored under this rule, so the two remain comparable. The
    existing class-1-only mAP is kept only as the historical C1 number.
- **Downstream.** Re-cache tune and test detections and OSNet embeddings for the selected
  mode. Every tracker result below is produced on this cache.
- **Detector control run** *(user decision, 2026-12-18)*:
  - Train a second detector: **MOT17-only @960 with the new labels**, with the same
    settings as the main run except for CrowdHuman.
  - Both runs are queued on the teammates' GPUs on 12/18–19.
  - This control is detector-side only: it gets detector metrics, plus B0 tracking on test
    if GPU time allows, but no full tracker table.
- **C1 update.** The report's detector comparison becomes three rows:

  | Detector | Isolates |
  |---|---|
  | MOT17 @640, old labels (existing) | — |
  | MOT17 @960, new labels (control) | Resolution + relabelling |
  | CrowdHuman + MOT17 @960, new labels (main) | CrowdHuman |

### 5.2 Baseline fixes shared by every method

These change the baseline. Old B0–P3 numbers become the "before" reference only.

- **F1 · Frame rate.** Ultralytics 8.4.237's `BYTETracker(args)` takes no frame rate. After
  construction, set `tracker.max_frames_lost = round(fps / 30 × track_buffer)`, with `fps`
  taken from `seqinfo.ini`.
  - Currently every sequence runs as 30 fps. MOT17-05 is 14 fps and MOT17-13 is 25 fps.
  - This rescales the stage-1 lost buffer to about 1 s for every sequence.
- **F2 · Shared detection thresholds.**
  - Select `track_high_thresh` and `new_track_thresh` on tune with B0, using a small grid
    with `new_track_thresh ≥ track_high_thresh`.
  - Apply the selected values to every method.
  - These were never tuned: the current values are Ultralytics defaults 0.25 / 0.25, and
    B0 has 12,186 false positives against 34,777 matches.
- **F3 · Appearance veto (B1 → B1′).**
  - Rule: in the first association, when both track memory and detection feature exist
    and cosine distance `1 − cos > τ_veto`, the pair is rejected (cost set above
    `match_thresh`). The existing gated fusion is otherwise unchanged.
  - Why: today appearance can only nudge the cost, scaled to `(1 − cos)/2` and weighted
    0.25, so it cannot stop a wrong IoU match when two people cross.
  - Selecting τ_veto: set it at the cosine distance where **1% of same-identity pairs**
    would be rejected, measured on the calibration pairs below. B1′ is the new appearance
    baseline.
- **Calibration pairs for τ_veto and τ_refind** *(my call, after builder check)*:
  - The C3 retrieval set is too clean: visibility ≥ 0.45, crops at least 5 frames apart,
    GT crops only.
  - Build pairs instead from **tune detections matched to GT** (IoU ≥ 0.5), using the
    frozen MSMT17 OSNet embeddings already cached for tune. Include all visibilities.
  - Memory side: the EMA memory (α = 0.10) of the GT identity's matched detections up to
    the previous frame.
  - Veto pairs: memory vs the next-frame detection.
  - Re-find pairs: memory vs detections after a gap of 5 or more frames in that
    identity's matched detections.
  - Report the threshold, and the pair counts behind it, separately for each pair type.
  - Tune data only, as before.

### 5.3 A · Camera-motion compensation (CMC) and PROP 1′

- **Estimator.**
  - Downscale the frame to half size and convert to grayscale.
  - `goodFeaturesToTrack`, then pyramidal LK optical flow to the next frame.
  - `estimateAffinePartial2D` with RANSAC, giving a 2×3 transform (rotation, uniform
    scale, translation) mapped back to full resolution.
  - Same idea as BoT-SORT's sparse-optical-flow GMC.
  - **No detection masking**, so the transform depends only on the images. Compute once
    per sequence over the tune and test frame ranges, cache it to NPZ, and reuse it for
    every detector.
  - Fallback: if fewer than a minimum number of inliers is found, use identity.
- **Applying it to the tracker.**
  - Warp every track in the pool and every unconfirmed track in the
    `_pre_first_associate` hook. Ultralytics calls this hook after Kalman prediction and
    before stage 1, which is BoT-SORT's order.
  - We write our own XYAH warp. Ultralytics' `multi_gmc` assumes an XYWH state, and its
    docstring says XYAH trackers must override it.
    - Centre and centre velocity: multiply by A, and add t to the centre only.
    - Height and height velocity: multiply by s = ‖A[:,0]‖.
    - Aspect ratio and its velocity: unchanged.
    - Covariance: J P Jᵀ, with J the matching block-diagonal Jacobian.
- **Applying it to PROP 1.** Warp the 7-sample center history in `motion.py` into the
  current frame's coordinates every frame, so motion states describe pedestrian motion,
  not camera motion.
- **Frame-rate-independent motion constants** *(my call, after builder check)*:
  - Scale `motion.py`'s per-frame constants by `30 / fps`, so that they equal the current
    values at 30 fps. This covers the speed thresholds 0.005, 0.007 and 0.004, and the
    offset cap 0.025.
  - The window stays at 7 samples, because the estimator's 3-frame-step structure needs
    exactly 7.
  - P1′ uses these constants. The old P1 stays only as the "before" reference.
- **Variants.**
  - **B1′+CMC**: the control.
  - **P1′ = B1′ + CMC + motion-state prediction.**
- **Sanity check.** On fixed-camera sequences 02, 04 and 09 the transforms should be near
  identity, and B1′+CMC should be close to B1′ there.

### 5.4 B · Re-find stage and PROP 2′

- **Placement.** Ultralytics' `_post_first_association` hook, after stage 1.
  - Stage 2 only touches Tracked tracks and low-score detections, so this hook is
    equivalent to running after stage 2.
  - It still comes **before** the unconfirmed-track association and new-track creation. A
    lost track can then reclaim a detection before a duplicate new ID is born.
  - Re-found tracks must be removed from `u_track`. Otherwise stage 2 sees them as
    Tracked and may mark them lost.
- **Candidates.**
  - Tracks: lost tracks whose appearance memory has been initialized. Under P2,
    initialization is deferred while overlapped.
  - Detections: high-score detections still unmatched after stage 1.
- **Gates.** All must pass:
  1. Appearance: cosine distance between the track memory and the detection feature
     `≤ τ_refind`.
     - Selected like τ_veto, from the C3 tune retrieval set, at a **1% false-match rate**
       on different-identity pairs.
  2. Position:
     - Center distance to the track's **last observed box** must be `≤ ρ × last height`.
       Use the last observed box, not the drifted Kalman prediction. With CMC enabled,
       that box is warped every frame.
     - Height ratio must be within 0.67–1.5.
     - ρ ∈ {1, 2, 3}, selected on tune by HOTA.
  3. Ambiguity: skip a detection if its best and second-best candidate tracks are within
     0.05 cosine distance of each other.
- **Assignment.** Hungarian on appearance distance among pairs that pass the gates.
  Matched tracks are re-activated with their old ID.
- **Lost lifetime for re-find.**
  - **2 s** (frame-rate scaled), fixed a priori because tune cannot observe long gaps.
  - The stage-1 lost buffer stays at the F1 value (about 1 s), so stage-1 IoU behaviour
    matches B1′.
- **Variants.**
  - **B1′+refind**: unprotected EMA memory.
  - **P2′ = P2 + refind**: protected memory.
  - The gap between them is the direct evidence for PROP 2.

### 5.5 Combined and post-processing

- **P3′** = CMC + motion states + protection + re-find.
- **Interpolation (offline).**
  - Linearly fill gaps of at most G frames inside each output track, with G ∈ {10, 20}
    chosen on tune.
  - Apply to B0 and P3′ only.
  - Report in a separate "offline" table.

## 6. Evaluation

**Main online table** on the MOT17 test half, final detector, one run each:

| Row | Purpose |
|---|---|
| B0 | Baseline after F1 and F2 |
| B1′ | Appearance baseline: B0 + OSNet + veto |
| P1 | Motion states without CMC, on the new baseline |
| B1′+CMC | CMC control |
| P1′ | PROP 1 over the CMC control |
| P2 | Protection without re-find, on the new baseline |
| B1′+refind | Re-find with unprotected memory |
| P2′ | PROP 2 = protection + re-find |
| B1′+CMC+refind | Control for P3′ |
| P3′ | Combined |

*(Rows P1, P2 and B1′+CMC+refind were added after the builder check.)* Each row is a CPU
replay of the same cache and runs on test exactly once.

**Separating tracker gain from detector gain** *(my call)*: also replay **B0 and P3′ on the
old 640 test cache**. Old B0 → new B0 measures the detector and baseline-fix effect. B0 →
P3′ on the same cache measures the tracker effect.

**Metrics.** HOTA, IDF1, MOTA, IDSW, DetA and AssA (TrackEval), plus three diagnostics:
- **Re-find count and re-find precision.** A re-find is correct when the matched GT
  identity, matched one-to-one at IoU ≥ 0.5, equals the GT identity of the track before it
  was lost.
- **Fixed vs moving camera groups.** Reuse `robustness.py`.
- **Visibility-dip recovery events.** Reuse the existing event definition.

**Robustness.** MOT20 transfer for B0 and P3′ with frozen MOT17 settings.
- *(My call, after builder check.)* Run it on the **existing complete 640 MOT20 cache**. Both
  rows use the same detector, so the tracker comparison is valid. The report states that
  the MOT20 detector differs from the final MOT17 one.
- MOT20 with the new detector is optional, only if GPU time is left after MOT17 re-caching.
- MOT20 still needs a CMC cache, which is CPU only.

**Offline table.** B0 and P3′, each with and without interpolation.

**Before/after.** The old locked B0–P3 at 640 stay in the report as the pre-optimization
reference, with the disclosure from §3.

## 7. Testing

- **Parity.** With each new feature switched off, the run reproduces its parent's MOT rows
  exactly:
  - B1′ with τ_veto = ∞ equals B1 under the same F1 and F2 settings;
  - CMC with identity transforms equals no CMC;
  - re-find disabled equals the parent.
- **Unit tests.**
  - The warp of position, velocity and covariance under a known affine transform.
  - The motion history warp.
  - Each re-find gate, including the ambiguity rule.
  - The interpolation output format.
- **Cache checks.** The CMC cache has one transform per frame for each sequence range, all
  finite, with an inlier count recorded.

## 8. Schedule

| Date | Work |
|---|---|
| 12/18–19 | We write the label and CrowdHuman conversion scripts and the training commands first. The 3080 Ti teammate downloads CrowdHuman and starts both trainings. Then we implement F1, F3 and the CMC cache, and run the F2 grid on the existing 640 tune cache. |
| 12/19–20 | Implement A and B with tests. Develop and select ρ and G on the existing 640 tune cache. |
| 12/21 | New detector ready → choose inference mode on tune → re-cache tune and test → re-confirm the tune selections → single test run of all rows, plus MOT20. |
| 12/22–23 | Report, slides, demo clips. |

**Fallback.** If the new detector is not cached by the end of 12/21, run the final table on
the PR #2 multiscale 640+960 cache and report the CrowdHuman detector as future work.

## 9. Risks

- **Short tune segments make selections noisy.** Mitigation: thresholds τ_veto and
  τ_refind come from the retrieval set, which has far more samples, and long horizons are
  fixed a priori.
- **Re-find may add wrong links.** The association study already showed that unrestricted
  far appearance links hurt. Mitigation: three gates, plus the precision diagnostic.
- **CMC may fail on low-texture or crowd-dominated frames.** Mitigation: inlier fallback to
  identity, and the static-camera sanity check.
- **The proposals may still show little gain.** The report states the measured result
  honestly. The controls still explain why.

## 10. Left to the builder

- Code structure and file names. Follow the repo's `run_*.py` and `compare_*.py` pattern.
- Exact grids for F2 and the minimum inlier count for CMC.
- CrowdHuman sampling ratio, epochs and batch size within the GPU budget.
- How to cache CMC transforms and how to merge the new runs into the existing results
  layout.
