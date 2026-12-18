"""v2 tracker: one configurable ByteTrack + OSNet tracker for every ablation row.

Flags map to the design (docs/superpowers/specs/2026-12-18-tracker-optimization-design.md):
F1 frame-rate buffers, F3 appearance veto, A CMC (+ P1 motion states), B re-find (+ P2 protection).
"""
import copy
from collections import Counter
from dataclasses import dataclass

import numpy as np

from cmc import warp_xyah
from motion import Motion
from run_b0 import BYTETracker, IterableSimpleNamespace
from run_b1 import ReIDTracker
from run_p2 import POLICY, overlap_risk, update_policy

BASE_TRACKER = dict(tracker_type="bytetrack", track_high_thresh=.25, track_low_thresh=.1, new_track_thresh=.25,
                    track_buffer=30, match_thresh=.8, fuse_score=True)


@dataclass
class RefindConfig:
    tau: float
    rho: float
    height_lo: float = .67
    height_hi: float = 1.5
    margin: float = .05
    seconds: float = 2.
    stage1_seconds: float = 1.


@dataclass
class TrackerConfig:
    track_high: float = .25
    new_track: float = .25
    fps: int = 30
    reid: bool = True
    weight: float = .25
    alpha: float = .10
    policy: str = "gated"
    veto: float | None = None
    cmc: bool = False
    motion: bool = False
    protection: bool = False
    refind: RefindConfig | None = None


def tracker_args(cfg):
    return dict(BASE_TRACKER, track_high_thresh=cfg.track_high, new_track_thresh=cfg.new_track)


def frames_for(fps, seconds):
    return round(fps * seconds)


def make_tracker(cfg):
    if cfg.reid:
        return TrackerV2(cfg)
    tracker = BYTETracker(IterableSimpleNamespace(**tracker_args(cfg)))
    tracker.max_frames_lost = round(cfg.fps / 30 * tracker.args.track_buffer)
    return tracker


class TrackerV2(ReIDTracker):
    def __init__(self, cfg):
        super().__init__(tracker_args(cfg), cfg.weight, cfg.alpha)
        self.cfg = cfg
        self.policy_name = cfg.policy
        self.policy = POLICY
        self.max_frames_lost = round(cfg.fps / 30 * self.args.track_buffer)
        self.counts = Counter()
        self.history = {}
        self.states = {}
        self.risk = None
        self.warp = None
        self.refind_log = []

    # --- A: camera-motion compensation after Kalman prediction, before stage 1 ------------
    def _pre_first_associate(self, strack_pool, unconfirmed, img, results_high):
        if self.cfg.cmc and self.warp is not None:
            for track in [*strack_pool, *unconfirmed]:
                track.mean, track.covariance = warp_xyah(track.mean, track.covariance, self.warp)
            for hist in self.history.values():
                if hasattr(hist, "warp"):
                    hist.warp(self.warp)

    # --- first-stage costs: P1 offset, then B1 gated fusion, then F3 veto -----------------
    def first_costs(self, strack_pool, detections):
        self.states = {}
        predicted = strack_pool
        if self.cfg.motion:
            predicted = []
            for track in strack_pool:
                hist = self.history.get(track.track_id)
                if hist and hist.frame == self.frame_id - 1:
                    self.counts[hist.state] += 1
                    if hist.state != "warmup":
                        self.states[track.track_id] = hist.state
                    if hist.state not in ("warmup", "move"):
                        track = copy.copy(track)
                        track.mean = track.mean.copy()
                        track.mean[:2] += hist.offset(self.frame_id, track.mean[4:6])
                predicted.append(track)
        costs = super().first_costs(predicted, detections)
        if self.cfg.veto is not None and strack_pool and detections:
            feats = self.features[[d.idx for d in detections]]
            present = np.any(feats, axis=1)
            for i, track in enumerate(strack_pool):
                old = self.memory.get(track.track_id)
                if old is None:
                    continue
                far = present & (1 - feats @ old > self.cfg.veto)
                costs[i, far] = np.maximum(costs[i, far], 1.)
                self.counts["vetoed"] += int(far.sum())
        return costs

    # --- appearance memory: P2 protection -------------------------------------------------
    def memory_rate(self, track):
        if not self.cfg.protection:
            return self.alpha
        tid = track.track_id
        action, rate = update_policy(self.risk[track.idx], tid in self.memory, self.alpha, self.policy)
        self.counts[action] += 1
        if action != "normal":
            state = self.states.get(tid)
            self.states[tid] = f"{state}/{action}" if state else action
        return rate

    def update(self, boxes, image):
        if self.cfg.protection:
            self.risk = overlap_risk(boxes, self.args.track_high_thresh)
        output = super().update(boxes, image)
        if self.cfg.motion:
            history = {}
            for track in self.tracked_stracks:
                if track.frame_id == self.frame_id:
                    hist = self.history.get(track.track_id) or Motion(self.cfg.fps)
                    x, y, _, h = boxes.xywh[track.idx]
                    hist.observe(self.frame_id, (x, y), h)
                    history[track.track_id] = hist
            self.history = history
        return output
