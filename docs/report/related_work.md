# Related Work (draft)

> Draft for the final report. Claims were checked against arXiv/journal abstracts, not full papers;
> read the cited sections before submission. Numbers in brackets refer to the reference list.

## 2.1 Tracking-by-detection and the role of the detector

Most online multi-object trackers follow the tracking-by-detection paradigm: a detector proposes boxes in
every frame and an association step links them into trajectories. SORT [1] associates detections with
Kalman-filter predictions by IoU, and DeepSORT [2] adds an appearance descriptor from a re-identification
(ReID) network. ByteTrack [3] showed that a strong detector combined with a simple two-stage association,
which also matches low-confidence boxes, reaches state-of-the-art results on MOT17 [4]. Earlier, Bergmann
et al. [5] found that dedicated tracking methods were not considerably better than a detector-driven
tracker on hard cases such as small or occluded objects and missing detections, and asked when a dedicated
tracking algorithm is necessary at all. Our study revisits this question on MOT17 with a controlled split:
we measure how much of the final improvement comes from the detector and how much from association.

## 2.2 Motion modelling and camera motion compensation

The constant-velocity Kalman filter is the default motion model in SORT-style trackers. OC-SORT [6] argues
that the linear assumption is acceptable for short occlusions but accumulates error over long ones, and
corrects it with observation-centric re-update and a direction-consistency (momentum) term; its largest
gains are reported on datasets with non-linear motion such as DanceTrack and KITTI. DanceTrack [7] was
built precisely because pedestrians in MOT17-style datasets have distinguishable appearance and regular,
often near-linear motion, so motion models have little room to matter there. Learned non-linear
predictors such as DiffMOT [8] target DanceTrack and SportsMOT and report performance comparable to
Kalman-based trackers on pedestrian datasets. PlugTrack [9] compared predictors track by track on MOT17
validation and found that the Kalman filter gave the best prediction on 60.3% of tracklets, ahead of
data-driven predictors.

Camera motion is a separate source of prediction error on moving-camera sequences. BoT-SORT [10] and
Deep OC-SORT [11] warp Kalman states with a global image transform estimated between frames, and
UCMCTrack [12] relies solely on motion cues, applying one camera-motion compensation consistently across a
sequence instead of frame by frame.

*Relation to our work.* PROP 1 replaces the constant-velocity prior with a causal motion-state model
(stop, move, accelerate, decelerate, turn). Consistent with [7] and [9], we find that on MOT17 with a strong
detector this model changes almost no assignment, while camera motion compensation gives a clear gain
concentrated on moving cameras (+3.2 HOTA on the moving-camera group).

## 2.3 Appearance memory under occlusion

Trackers that use ReID must decide how a track's appearance representation is updated. DeepSORT [2]
stores a gallery of past features, whereas StrongSORT [13] replaces the gallery with an exponential moving
average (EMA) and reports better matching at lower cost. Because a detection crop during occlusion may
contain the occluding person, several methods slow down or suspend the update when the observation is
unreliable. Deep OC-SORT [11] scales the EMA weight by detection confidence ("dynamic appearance") and
reports consistent improvements on MOT17, MOT20 and DanceTrack validation. Deep LG-Track [14] weights historical and current
features by appearance clarity and localisation accuracy. Occlusion-aware trackers keep the features of occluded targets unchanged
[15], and FC-Track [16] suppresses unreliable appearance updates under high overlap using an
intersection-over-area filter, reporting 66.95 HOTA on MOT17 test. Appearance is
also used to gate motion association: BoT-SORT [10] combines IoU and ReID distance and masks
appearance matches outside a distance threshold.

*Relation to our work.* PROP 2 belongs to this family: it defers, freezes or slows the memory update when a
detection overlaps another high-confidence detection. Unlike [11] and [16], we find that on MOT17 with a
strong detector the protection lowers accuracy, and we trace the loss to an interaction that, to our
knowledge, has not been reported: a hard appearance veto whose threshold is calibrated on unprotected
memory rejects correct matches when the memory is protected (protection costs 0.16 HOTA without the veto
and 1.63 with it on the tune split). Protected memory is closer to the person's clean appearance, but it
identifies the person no better at reappearance. Our appearance veto and re-find follow the gating idea
of [10] and the long-term ReID recovery of [2], with thresholds calibrated from ground-truth distance
statistics on a held-out tune split.

## References

1. A. Bewley, Z. Ge, L. Ott, F. Ramos, B. Upcroft. Simple Online and Realtime Tracking. ICIP 2016.
2. N. Wojke, A. Bewley, D. Paulus. Simple Online and Realtime Tracking with a Deep Association Metric. ICIP 2017.
3. Y. Zhang et al. ByteTrack: Multi-Object Tracking by Associating Every Detection Box. ECCV 2022. arXiv:2110.06864.
4. A. Milan, L. Leal-Taixé, I. Reid, S. Roth, K. Schindler. MOT16: A Benchmark for Multi-Object Tracking. arXiv:1603.00831, 2016.
5. P. Bergmann, T. Meinhardt, L. Leal-Taixé. Tracking without Bells and Whistles. ICCV 2019. arXiv:1903.05625.
6. J. Cao et al. Observation-Centric SORT: Rethinking SORT for Robust Multi-Object Tracking. CVPR 2023. arXiv:2203.14360.
7. P. Sun et al. DanceTrack: Multi-Object Tracking in Uniform Appearance and Diverse Motion. CVPR 2022. arXiv:2111.14690.
8. W. Lv et al. DiffMOT: A Real-time Diffusion-based Multiple Object Tracker with Non-linear Prediction. CVPR 2024. arXiv:2403.02075.
9. S. Kim, S. Lee, M. Cho. PlugTrack: Multi-Perceptive Motion Analysis for Adaptive Fusion in Multi-Object Tracking. AAAI 2026. arXiv:2511.13105.
10. N. Aharon, R. Orfaig, B.-Z. Bobrovsky. BoT-SORT: Robust Associations Multi-Pedestrian Tracking. arXiv:2206.14651, 2022.
11. G. Maggiolino, A. Ahmad, J. Cao, K. Kitani. Deep OC-SORT: Multi-Pedestrian Tracking by Adaptive Re-Identification. ICIP 2023. arXiv:2302.11813.
12. K. Yi, K. Luo, X. Luo, J. Huang, H. Wu, R. Hu, W. Hao. UCMCTrack: Multi-Object Tracking with Uniform Camera Motion Compensation. AAAI 2024. arXiv:2312.08952.
13. Y. Du et al. StrongSORT: Make DeepSORT Great Again. IEEE TMM 2023. arXiv:2202.13514.
14. T. Meng, C. Fu, X. Yan, Z. Liang, P. Ji, J. Wang, T. Huang. Deep LG-Track: An Enhanced Localization-Confidence-Guided Multi-Object Tracker. arXiv:2504.01457, 2025.
15. X. Zhou, S. Chan, C. Qiu, X. Jiang, T. Tang. Multi-Target Tracking Based on a Combined Attention Mechanism and Occlusion Sensing in a Behavior-Analysis System. Sensors 23(6):2956, 2023.
16. C. Ju, Z. Zhao, A. Namiki. FC-Track: Overlap-Aware Post-Association Correction for Online Multi-Object Tracking. arXiv:2603.12758, 2026.

Also cite where the method section uses them: OSNet (K. Zhou et al., ICCV 2019), CrowdHuman (S. Shao et al.,
arXiv:1805.00123), HOTA (J. Luiten et al., IJCV 2021), MOT20 (P. Dendorfer et al., arXiv:2003.09003).
