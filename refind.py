"""Appearance-led recovery adapted from opt/v2, limited to would-be new tracks."""

import numpy as np
from ultralytics.trackers.basetrack import TrackState

from exp_d_cmc import CMCConditionalTracker


def unambiguous_pairs(cost, tau, margin):
    """Return mutual nearest pairs with a clear lead in both directions."""
    best_track = np.argmin(cost, axis=0)
    best_detection = np.argmin(cost, axis=1)
    for i, j in enumerate(best_detection):
        value = cost[i, j]
        if best_track[j] != i or value > tau:
            continue
        if cost.shape[1] > 1 and np.partition(cost[i], 1)[1] - value < margin:
            continue
        if cost.shape[0] > 1 and np.partition(cost[:, j], 1)[1] - value < margin:
            continue
        yield i, j


class RefindTracker(CMCConditionalTracker):
    def __init__(self, cfg, tau, *, radius, margin, height_ratio, min_missing, **kwargs):
        super().__init__(cfg, **kwargs)
        self.tau = tau
        self.radius, self.margin = radius, margin
        self.height_ratio, self.min_missing = height_ratio, min_missing
        self.events = []

    def _init_new_tracks(self, u_detection, detections, activated, refind=None):
        pending = [j for j in u_detection if detections[j].score >= self.args.new_track_thresh]
        lost = [t for t in self.lost_stracks if t.state == TrackState.Lost
                and self.min_missing <= self.frame_id - t.end_frame - 1 < self.max_frames_lost
                and t.track_id in self.memory]
        if not pending or not lost:
            return super()._init_new_tracks(u_detection, detections, activated, refind)

        dets = [detections[j] for j in pending]
        features = self.features[[d.idx for d in dets]]
        templates = np.stack([self.memory[t.track_id] for t in lost])
        pred = np.stack([t.mean[:4] for t in lost])
        xywh = np.stack([d.xywh for d in dets])
        height = np.maximum(pred[:, 3:4], 1e-6)
        center = np.linalg.norm(pred[:, None, :2] - xywh[None, :, :2], axis=2) / height
        ratio = xywh[None, :, 3] / height
        low, high = self.height_ratio
        allowed = ((center <= self.radius) & (ratio >= low) & (ratio <= high)
                   & np.any(features, axis=1))
        distances = 1 - np.clip(templates @ features.T, -1, 1)
        cost = np.where(allowed, distances, np.inf)
        consumed = set()
        for i, j in unambiguous_pairs(cost, self.tau, self.margin):
            track, detection = lost[i], dets[j]
            self.events.append(dict(frame=self.frame_id, previous_frame=track.end_frame,
                                    track_id=track.track_id, detection_index=detection.idx,
                                    missing_frames=self.frame_id - track.end_frame - 1,
                                    cosine_distance=round(float(cost[i, j]), 6),
                                    center_in_heights=round(float(center[i, j]), 6),
                                    height_ratio=round(float(ratio[i, j]), 6)))
            self._apply_match(track, detection, activated, refind)
            consumed.add(pending[j])
        return super()._init_new_tracks([j for j in u_detection if j not in consumed],
                                        detections, activated, refind)
