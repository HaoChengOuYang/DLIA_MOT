"""P1 first-pass position correction with P2 post-assignment appearance writes."""
from run_p1 import MotionTracker, run_cached
from run_p2 import POLICY, overlap_risk, update_policy
from run_b1 import digest, ROOT


class CombinedTracker(MotionTracker):
    def __init__(self, cfg, motion=True, protection=True):
        super().__init__(cfg, enabled=motion)
        self.protection = protection
        self.policy = cfg.get("protection", POLICY)

    def update(self, boxes, image):
        if self.protection:
            self.risk = overlap_risk(boxes, self.args.track_high_thresh)
        return super().update(boxes, image)

    def memory_rate(self, track):
        if not self.protection:
            return self.alpha
        tid = track.track_id
        action, rate = update_policy(self.risk[track.idx], tid in self.memory, self.alpha, self.policy)
        self.counts[action] += 1
        if action != "normal":
            state = self.states.get(tid)
            self.states[tid] = f"{state}/{action}" if state else action
            if state in ("accel", "decel", "turn", "stop"):
                self.counts["joint_actions"] += 1
        return rate


if __name__ == "__main__":
    run_cached("P3", CombinedTracker, {
        "protection": POLICY,
        "motion_source_sha256": digest(ROOT / "motion.py"),
        "protection_source_sha256": digest(ROOT / "run_p2.py"),
        "combined_source_sha256": digest(ROOT / "run_p3.py"),
    }, "combined_counts")
