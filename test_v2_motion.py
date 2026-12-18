import unittest

import numpy as np
from ultralytics.engine.results import Boxes

from motion import Motion
from tracker_v2 import TrackerConfig, make_tracker


def history(points, fps=30):
    m = Motion(fps=fps)
    for frame, point in enumerate(points, 1):
        m.observe(frame, point, 100)
    return m


class MotionFpsTest(unittest.TestCase):
    def test_fps_scaling(self):
        slow = [(i * .6, 0) for i in range(8)]  # 0.006 heights per frame
        self.assertEqual(history(slow, fps=30).state, "move")
        self.assertEqual(history(slow, fps=15).state, "stop")

    def test_default_unchanged(self):
        for points, state in [([(i * 3, 0) for i in range(8)], "move"), ([(i % 2, 0) for i in range(8)], "stop"),
                              ([(i * i, 0) for i in range(8)], "accel")]:
            self.assertEqual(history(points).state, state)

    def test_offset_cap_scales(self):
        accel = [(i * i, 0) for i in range(8)]
        self.assertEqual(history(accel, fps=30).offset(9, np.zeros(2))[0], 2.5)
        self.assertEqual(history(accel, fps=15).offset(9, np.zeros(2))[0], 5.)

    def test_warp_translation(self):
        m = history([(i * i, 0) for i in range(8)])
        before = m.offset(9, np.array([7., 0]))
        first = m.samples[0]
        m.warp(np.array([[1., 0, 30], [0, 1, -10]]))
        self.assertEqual(m.samples[0][:2], (first[0] + 30, first[1] - 10))
        np.testing.assert_allclose(m.offset(9, np.array([7., 0])), before)

    def test_warp_scale(self):
        m = history([(i * 3, 0) for i in range(8)])
        m.warp(np.array([[2., 0, 0], [0, 2, 0]]))
        self.assertEqual(m.samples[-1][2], 200)
        np.testing.assert_allclose(m.velocity, [6, 0])

    def test_tracker_uses_fps(self):
        tracker = make_tracker(TrackerConfig(motion=True, fps=15))
        tracker.features = np.array([[1., 0.]], np.float32)
        tracker.update(Boxes(np.array([[0, 0, 20, 60, .95, 0]], np.float32), (1, 1)), None)
        self.assertEqual(tracker.history[1].scale, 2.)


if __name__ == "__main__":
    unittest.main()
