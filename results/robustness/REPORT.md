# Phase 4 robustness and failure analysis

This analysis uses the five locked MOT17 runs on 2,659 held-out frames.
P3 recorded the fewest ID switches in both camera groups, tying P2 in
the fixed-camera group. It retained more identities than B1 after
visibility dips, but tied P2 on the aggregate recovery counts.

## Camera motion

| Method | Fixed HOTA | Fixed IDF1 | Fixed MOTA | Fixed IDSW | Moving HOTA | Moving IDF1 | Moving MOTA | Moving IDSW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 47.22 | 54.37 | 40.20 | 414 | 42.98 | 51.53 | 41.19 | 283 |
| B1 | 47.55 | 54.80 | 40.03 | 429 | 41.99 | 49.88 | 41.33 | 262 |
| P1 | 47.75 | 55.12 | 39.88 | 440 | 42.16 | 50.07 | 41.37 | 262 |
| P2 | 47.14 | 55.66 | 40.26 | 384 | 42.53 | 50.54 | 41.21 | 252 |
| P3 | 47.66 | 55.83 | 40.32 | 384 | 42.99 | 51.32 | 41.27 | 251 |

TrackEval combines sequences separately for the two groups. The fixed
group contains 02, 04 and 09 with 1,088 frames and 37,031 valid GT
boxes. The moving group contains 05, 10, 11 and 13 with 1,571 frames
and 17,011 GT boxes. Camera labels follow the [MOTChallenge benchmark sequence table](https://tuprints.ulb.tu-darmstadt.de/server/api/core/bitstreams/fc77a101-b06b-4ece-9848-62e57618b02a/content#page=30).

P3 saved 45 switches versus B1 on fixed cameras and 11 on moving cameras.
On moving cameras P3 and B0 differed by only 0.0110 HOTA points, and B0
had higher IDF1. All 33,592 GT boxes in frames with at least 30 labeled
pedestrians came from fixed-camera sequences. Density, camera motion and
scene composition are confounded in this split.

## Visibility, density and estimated motion

![GT match rate by visibility and ID changes by frame density](condition_diagnostics.png)

- **Visibility.** P3 matched 86.78% of high-visibility GT boxes and
  36.75% of low-visibility boxes. On low-visibility consecutive matched
  pairs P3 changed IDs 51.71 times per 1,000 pairs, versus 58.32 for B1
  and 51.98 for P2.
- **Crowding.** The P3 diagnostic measured 7.44, 36.09 and 23.31 changes
  per 1,000 matched pairs for frames with fewer than 15, 15–29, and at
  least 30 people, respectively. The pattern varies with scene composition.
  On [MOT20](../mot20/REPORT.md), P2 led HOTA, IDF1 and switch count.
  The shared detector yielded an optimistic recall ceiling of 30.91%
  even with perfect assignment and no lost tracks.
- **Motion.** P1 versus B1 changed adjacent matched ID counts from
  31 to 31 during acceleration, 12 to 13 during braking, 19 to 20
  during turns, and 418 to 418 during stops. These bins rely on the
  existing image-plane state heuristic with GT history and can reflect
  camera motion. The diagnostic does not show a consistent improvement
  in ID continuity from adaptive prediction alone.
- **Combined events.** P2 and P3 each recovered the same ID in 34 of
  96 visibility events. B0, B1 and P1 each recovered 27. Within the 64
  events that included an estimated turn or stop, P2 and P3 each
  recovered 19 and B0, B1 and P1 each recovered 13. The aggregate
  recovery count shows no incremental benefit from adding motion to P2.

The diagnostic matches valid GT and tracks one-to-one per frame at IoU
at least 0.50. Adjacent-pair rates condition on both frames being matched
and omit changes across gaps. They differ from TrackEval IDSW. Visibility
bins are <0.30, 0.30 to below 0.70, and at least 0.70. Visibility can
reflect truncation as well as occlusion. The event analysis uses the
prior locked visibility events. Motion labels come from frames preceding
each observation. These measurements are descriptive on one test split.

## Case clips

Both clips are from moving-camera MOT17-05. They follow one annotated
pedestrian in a crop shared across panels. Each method has its own ID
series. The event labels use the previously defined endpoint recovery
rule, and the frame labels show source frame numbers.

- [Retained ID](retained_id.mp4) for GT 128. P3 and B0 preserve their
  original IDs across the visibility dip. B1, P1 and P2 assign new IDs.
- [Changed ID](changed_id.mp4) for GT 89. All five methods assign new
  IDs after the visibility dip. This is a counterexample to guaranteed
  recovery even with appearance protection.

Run `robustness.py` for the tables and chart and `robustness_cases.py`
for the clips from the repository root using the original MOT17 files,
the prior B0 split-local GT and the frozen association-study tracks.
See the [camera scores](camera_trackeval.csv), [condition data](condition_diagnostics.csv),
[event outcomes](visibility_motion_events.csv) and [case frame windows](cases.csv).
