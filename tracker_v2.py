"""v2 tracker: one configurable ByteTrack + OSNet tracker for every ablation row.

Flags map to the design (docs/superpowers/specs/2026-12-18-tracker-optimization-design.md):
F1 frame-rate buffers, F3 appearance veto, A CMC (+ P1 motion states), B re-find (+ P2 protection).
"""
import copy
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics.trackers.basetrack import TrackState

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
        self.dormant = []   # lost beyond the stage-1 window, kept only for re-find (B)
        self.last_box = {}  # track_id -> (cx, cy, h) of the last detection it was updated with
        self.refind_frames = frames_for(cfg.fps, cfg.refind.seconds) if cfg.refind else 0
        if cfg.refind:
            self.max_frames_lost = frames_for(cfg.fps, cfg.refind.stage1_seconds)

    # --- A: camera-motion compensation after Kalman prediction, before stage 1 ------------
    def _pre_first_associate(self, strack_pool, unconfirmed, img, results_high):
        if self.cfg.cmc and self.warp is not None:
            for track in [*strack_pool, *unconfirmed]:
                track.mean, track.covariance = warp_xyah(track.mean, track.covariance, self.warp)
            for hist in self.history.values():
                if hasattr(hist, "warp"):
                    hist.warp(self.warp)
            A, t = self.warp[:, :2], self.warp[:, 2]
            s = float(np.linalg.norm(A[:, 0]))
            self.last_box = {k: np.array([*(A @ v[:2] + t), v[2] * s]) for k, v in self.last_box.items()}

    # --- B: lost tracks past the stage-1 window wait in `dormant` instead of being removed -
    def _remove_stale_lost(self, removed):
        if not self.cfg.refind:
            return super()._remove_stale_lost(removed)
        for track in self.lost_stracks:
            if self.frame_id - track.end_frame > self.max_frames_lost:
                self.dormant.append(track)
        self.lost_stracks = [t for t in self.lost_stracks if t not in self.dormant]
        for track in self.dormant:
            if self.frame_id - track.end_frame > self.refind_frames:
                track.mark_removed()
                removed.append(track)
        self.dormant = [t for t in self.dormant if t.state != TrackState.Removed]

    # --- B: appearance-led re-find of lost tracks, before unconfirmed/new-track handling --
    def _post_first_association(self, strack_pool, detections, u_track, u_detection, activated, refind):
        rc = self.cfg.refind
        if not rc or not len(u_detection):
            return u_track, u_detection
        cands = [t for t in self.lost_stracks if t.state == TrackState.Lost] + self.dormant
        cands = [t for t in cands if t.track_id in self.memory and t.track_id in self.last_box]
        dets = [detections[j] for j in u_detection]
        if not cands:
            return u_track, u_detection
        feats = self.features[[d.idx for d in dets]]
        dist = np.full((len(cands), len(dets)), np.inf)
        for i, track in enumerate(cands):
            cx, cy, h = self.last_box[track.track_id]
            app = 1 - feats @ self.memory[track.track_id]
            for j, det in enumerate(dets):
                if not np.any(feats[j]) or app[j] > rc.tau:
                    continue
                x, y, _, hd = det.xywh
                if np.hypot(x - cx, y - cy) <= rc.rho * h and rc.height_lo <= hd / h <= rc.height_hi:
                    dist[i, j] = app[j]
        for j in range(len(dets)):
            ranked = np.sort(dist[np.isfinite(dist[:, j]), j])
            if len(ranked) >= 2 and ranked[1] - ranked[0] < rc.margin:
                dist[:, j] = np.inf
                self.counts["refind_ambiguous"] += 1
        if not np.isfinite(dist).any():
            return u_track, u_detection
        rows, cols = linear_sum_assignment(np.where(np.isfinite(dist), dist, 1e6))
        used = set()
        for i, j in zip(rows, cols):
            if not np.isfinite(dist[i, j]):
                continue
            track = cands[i]
            self._apply_match(track, dets[j], activated, refind)
            self.refind_log.append((self.frame_id, track.track_id))
            used.add(j)
            if track in self.dormant:
                self.dormant.remove(track)
            elif track in strack_pool:
                u_track = [k for k in u_track if strack_pool[k] is not track]
        return u_track, [u for k, u in enumerate(u_detection) if k not in used]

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
        before = dict(self.memory) if self.cfg.refind else {}
        output = super().update(boxes, image)
        for track in self.dormant:  # ReIDTracker prunes memory to tracked + lost; dormant tracks keep theirs
            if track.track_id in before:
                self.memory.setdefault(track.track_id, before[track.track_id])
        for track in self.tracked_stracks:
            if track.frame_id == self.frame_id:
                x, y, _, h = boxes.xywh[track.idx]
                self.last_box[track.track_id] = np.array([x, y, h], float)
        live = {t.track_id for t in self.tracked_stracks + self.lost_stracks + self.dormant}
        self.last_box = {k: v for k, v in self.last_box.items() if k in live}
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


# --- ablation rows ------------------------------------------------------------------------
VARIANTS = {
    "B0": dict(reid=False),
    "B1p": dict(),
    "P1": dict(motion=True),
    "B1p_CMC": dict(cmc=True),
    "P1p": dict(cmc=True, motion=True),
    "P2": dict(protection=True),
    "B1p_refind": dict(refind=True),
    "P2p": dict(protection=True, refind=True),
    "B1p_CMC_refind": dict(cmc=True, refind=True),
    "P3p": dict(cmc=True, motion=True, protection=True, refind=True),
}
DISPLAY = {"B0": "B0", "B1p": "B1′", "P1": "P1", "B1p_CMC": "B1′+CMC", "P1p": "P1′", "P2": "P2",
           "B1p_refind": "B1′+refind", "P2p": "P2′", "B1p_CMC_refind": "B1′+CMC+refind", "P3p": "P3′"}


def config_for(row, locks):
    """TrackerConfig for an ablation row; locks holds track_high, new_track, tau_veto, tau_refind and rho."""
    flags = dict(VARIANTS[row])
    cfg = TrackerConfig(track_high=locks.get("track_high", .25), new_track=locks.get("new_track", .25), **{
        k: v for k, v in flags.items() if k != "refind"})
    if cfg.reid:
        cfg.veto = locks.get("tau_veto")
    if flags.get("refind"):
        cfg.refind = RefindConfig(tau=locks["tau_refind"], rho=locks["rho"])
    return cfg
