import unittest

import numpy as np
from ultralytics.engine.results import Boxes

from test_v2_tracker import frames, run
from tracker_v2 import RefindConfig, TrackerConfig, make_tracker

E1 = np.array([1., 0.], np.float32)
EMPTY = (np.zeros((0, 6), np.float32), np.zeros((0, 2), np.float32))


def unit(deg):
    r = np.radians(deg)
    return np.array([np.cos(r), np.sin(r)], np.float32)


def box(x, h=100., conf=.95):
    return [x, 100, x + 40, 100 + h, conf, 0]


def scenario(return_x=250., feature=E1, gap=15):
    """One person (E1) at x=100 for frames 1-10, absent for `gap` frames, then back at return_x."""
    seen = [(np.array([box(100)], np.float32), E1[None])] * 10
    back = [(np.array([box(return_x)], np.float32), feature[None])] * 2
    return seen + [EMPTY] * gap + back


def ids(output):
    return [int(r[4]) for r in output]


def refind_tracker(rho=2., tau=.3, **flags):
    return make_tracker(TrackerConfig(refind=RefindConfig(tau=tau, rho=rho), **flags))


class RefindTest(unittest.TestCase):
    def test_refind_same_id(self):
        tracker = refind_tracker(rho=2.)
        out = run(tracker, scenario())
        self.assertEqual(ids(out[25]), [1])  # frame 26, centre moved 150 px = 1.5 h
        self.assertEqual(tracker.refind_log, [(26, 1)])

    def test_rho_gate(self):
        tracker = refind_tracker(rho=1.)
        out = run(tracker, scenario())
        self.assertNotIn(1, ids(out[25]))
        self.assertEqual(tracker.refind_log, [])

    def test_appearance_gate(self):
        tracker = refind_tracker()
        out = run(tracker, scenario(feature=unit(90)))
        self.assertNotIn(1, ids(out[25]))

    def test_beyond_stage1_window(self):
        tracker = refind_tracker()  # 30 fps: stage 1 keeps 30 lost frames, re-find 60
        out = run(tracker, scenario(return_x=100., gap=45))
        self.assertEqual(ids(out[55]), [1])
        self.assertEqual(tracker.refind_log, [(56, 1)])

    def test_expired_after_lifetime(self):
        tracker = refind_tracker()
        out = run(tracker, scenario(return_x=100., gap=70))
        self.assertNotIn(1, ids(out[80]) + ids(out[81]))

    def test_ambiguity(self):
        tracker = refind_tracker(tau=.3, rho=3.)
        a, b = unit(25.84), unit(-28.36)  # cosine distance 0.10 and 0.12 from E1
        seen = [(np.array([box(100), box(300)], np.float32), np.stack([a, b]))] * 10
        back = [(np.array([box(200)], np.float32), E1[None])]
        run(tracker, seen + [EMPTY] * 15 + back)
        self.assertEqual(tracker.refind_log, [])
        control = make_tracker(TrackerConfig(refind=RefindConfig(tau=.3, rho=3., margin=0.)))
        run(control, seen + [EMPTY] * 15 + back)
        self.assertEqual(control.refind_log, [(26, 1)])

    def test_refound_track_stays_tracked(self):
        tracker = refind_tracker()
        out = run(tracker, scenario())
        self.assertEqual(ids(out[26]), [1])
        self.assertIn(1, [t.track_id for t in tracker.tracked_stracks])
        self.assertNotIn(1, [t.track_id for t in tracker.lost_stracks + tracker.dormant])

    def test_empty_frames(self):
        tracker = refind_tracker(protection=True, motion=True)
        self.assertEqual(run(tracker, [EMPTY] * 3 + scenario() + [EMPTY] * 3)[-1], [])

    def test_never_matching_refind_equals_parent(self):
        for seed, flags in enumerate([{}, dict(protection=True), dict(motion=True, protection=True)]):
            with self.subTest(flags=flags):
                data = frames(seed + 7, n=120)
                parent = run(make_tracker(TrackerConfig(**flags)), data)
                self.assertEqual(run(refind_tracker(tau=-1., **flags), data), parent)


if __name__ == "__main__":
    unittest.main()
