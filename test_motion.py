import unittest
import numpy as np
from motion import Motion


def history(points):
    m = Motion()
    for frame, point in enumerate(points, 1):
        m.observe(frame, point, 100)
    return m


class MotionTests(unittest.TestCase):
    def test_linear_and_jitter(self):
        for points, state in [([(i*3, 0) for i in range(8)], "move"),
                              ([(i%2, 0) for i in range(8)], "stop")]:
            m = history(points)
            self.assertEqual(m.state, state)
            self.assertEqual(m.offset(9, np.array([2., 0]))[0], 0 if state == "move" else -1.2)

    def test_acceleration_and_braking(self):
        for xs, state, sign in [([i*i for i in range(8)], "accel", 1),
                                ([-(7-i)**2 for i in range(8)], "decel", -1)]:
            m = history([(x, 0) for x in xs])
            self.assertEqual(m.state, state)
            self.assertEqual(m.offset(9, np.array([7., 0]))[0], sign*2.5)

    def test_turn_and_gap(self):
        m = history([(min(i, 3)*4, max(i-3, 0)*4) for i in range(8)])
        self.assertEqual(m.state, "turn")
        shift = m.offset(9, np.array([4., 0]))
        self.assertLess(shift[0], 0)
        self.assertGreater(shift[1], 0)
        self.assertLessEqual(np.linalg.norm(shift), 2.50001)
        np.testing.assert_array_equal(m.offset(10, np.array([4., 0])), [0, 0])
        m.observe(10, (10, 10), 100)
        self.assertEqual(m.state, "warmup")

    def test_disabled_reproduces_b1(self):
        from check_replay import check, ROOT
        split = "tune/MOT17-02-FRCNN"
        if not (ROOT / "runs/b1" / split / "metrics.csv").exists():
            self.skipTest("Requires B1 tune outputs")
        check("B1", split, disable_motion=True)
