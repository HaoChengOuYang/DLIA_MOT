import unittest

import numpy as np
from ultralytics.engine.results import Boxes

from run_b1 import ReIDTracker
from run_p1 import MotionTracker
from run_p2 import ProtectedTracker
from run_p3 import CombinedTracker
from tracker_v2 import BASE_TRACKER, TrackerConfig, TrackerV2, make_tracker


def frames(seed=0, n=50, people=6, dim=16):
    """Random walkers with jitter, occasional dropouts and noisy identity features."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform(50, 600, (people, 2))
    vel = rng.normal(0, 3, (people, 2))
    ident = rng.normal(size=(people, dim))
    out = []
    for _ in range(n):
        pos += vel + rng.normal(0, 1.5, pos.shape)
        keep = rng.random(people) > .15
        boxes, feats = [], []
        for p in np.flatnonzero(keep):
            x, y = pos[p]
            conf = rng.uniform(.05, .99)
            boxes.append([x, y, x + 40, y + 100, conf, 0])
            f = ident[p] + rng.normal(0, .3, dim)
            feats.append(f / np.linalg.norm(f) if conf >= .25 else np.zeros(dim))
        out.append((np.array(boxes, np.float32).reshape(-1, 6), np.array(feats, np.float32).reshape(-1, dim)))
    return out


def run(tracker, data):
    result = []
    for boxes, feats in data:
        tracker.features = feats
        result.append(tracker.update(Boxes(boxes, (1, 1)), None).round(4).tolist())
    return result


class TrackerV2Test(unittest.TestCase):
    def test_fps_buffers(self):
        self.assertEqual(make_tracker(TrackerConfig(fps=14)).max_frames_lost, 14)
        self.assertEqual(make_tracker(TrackerConfig(fps=25)).max_frames_lost, 25)
        self.assertEqual(make_tracker(TrackerConfig(fps=14, reid=False)).max_frames_lost, 14)
        self.assertEqual(make_tracker(TrackerConfig()).max_frames_lost, 30)

    def test_veto_none_equals_b1(self):
        data = frames()
        old = ReIDTracker(BASE_TRACKER, .25, .1)
        old.policy_name = "gated"
        self.assertEqual(run(make_tracker(TrackerConfig()), data), run(old, data))

    def test_motion_protection_equal_locked_classes(self):
        cfg = dict(tracker=BASE_TRACKER, weight=.25, alpha=.1)
        cases = [(dict(motion=True), MotionTracker), (dict(protection=True), ProtectedTracker),
                 (dict(motion=True, protection=True), CombinedTracker)]
        for seed, (flags, cls) in enumerate(cases):
            with self.subTest(cls=cls.__name__):
                data = frames(seed + 1)
                old = cls(cfg)
                old.policy_name = "gated"
                self.assertEqual(run(make_tracker(TrackerConfig(**flags)), data), run(old, data))

    def test_veto_blocks_dissimilar(self):
        e1, e2 = np.array([1., 0.], np.float32), np.array([0., 1.], np.float32)
        a, b = [0, 0, 10, 20, .95, 0], [40, 0, 50, 20, .95, 0]
        history = [(np.array([a, b], np.float32), np.stack([e1, e2]))] * 5
        swap = [(np.array([a], np.float32), e2[None])]
        plain = run(make_tracker(TrackerConfig()), history + swap)
        vetoed = run(make_tracker(TrackerConfig(veto=.3)), history + swap)
        a_id = plain[0][0][4]
        self.assertIn(a_id, [r[4] for r in plain[-1]])
        self.assertNotIn(a_id, [r[4] for r in vetoed[-1]])

    def test_empty_frame(self):
        tracker = make_tracker(TrackerConfig(veto=.3, motion=True, protection=True))
        data = frames(n=5, dim=512) + [(np.zeros((0, 6), np.float32), np.zeros((0, 512), np.float32))]
        self.assertEqual(run(tracker, data)[-1], [])


if __name__ == "__main__":
    unittest.main()
