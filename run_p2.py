"""P2: protect appearance memory after assignment without changing motion."""
from collections import Counter

import numpy as np
from run_b1 import ReIDTracker, digest, ROOT
from run_p1 import run_cached


POLICY = {"moderate_iou": 0.20, "severe_iou": 0.45, "moderate_multiplier": 0.5}


def overlap_risk(boxes, threshold):
    """Maximum IoU with a different high-confidence detection in this frame."""
    risk = np.zeros(len(boxes), dtype=np.float32)
    selected = np.flatnonzero(boxes.conf >= threshold)
    if len(selected) < 2:
        return risk
    xy = boxes.xyxy[selected]
    size = np.maximum(0, np.minimum(xy[:, None, 2:], xy[:, 2:]) -
                      np.maximum(xy[:, None, :2], xy[:, :2]))
    inter = size.prod(axis=2)
    area = np.maximum(0, xy[:, 2:]-xy[:, :2]).prod(axis=1)
    iou = inter / np.maximum(area[:, None]+area-inter, 1e-9)
    np.fill_diagonal(iou, 0)
    risk[selected] = iou.max(axis=1)
    return risk


def update_policy(value, initialized, alpha, policy):
    if value >= policy["moderate_iou"] and not initialized:
        return "defer", 0.
    if value >= policy["severe_iou"]:
        return "freeze", 0.
    if value >= policy["moderate_iou"]:
        return "slow", alpha * policy["moderate_multiplier"]
    return "normal", alpha


class ProtectedTracker(ReIDTracker):
    def __init__(self, cfg, enabled=True):
        super().__init__(cfg["tracker"], cfg["weight"], cfg["alpha"])
        self.policy = cfg.get("protection", POLICY)
        self.enabled = enabled
        self.counts = Counter()

    def update(self, boxes, image):
        self.states = {}
        self.risk = overlap_risk(boxes, self.args.track_high_thresh)
        return super().update(boxes, image)

    def memory_rate(self, track):
        if not self.enabled:
            return self.alpha
        value = self.risk[track.idx]
        tid = track.track_id
        action, rate = update_policy(value, tid in self.memory, self.alpha, self.policy)
        self.counts[action] += 1
        if action != "normal":
            self.states[tid] = action
        return rate


if __name__ == "__main__":
    run_cached("P2", ProtectedTracker, {"protection": POLICY,
               "protection_source_sha256": digest(ROOT / "run_p2.py")}, "update_counts")
