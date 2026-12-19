import unittest
import numpy as np
from run_b1 import Boxes, ROOT
from run_p2 import ProtectedTracker, overlap_risk
from eval_recovery import events, outcome
from ultralytics.utils import YAML
from ultralytics.utils.checks import check_yaml


class TestProtection(unittest.TestCase):
    def test_recovery(self):
        vis = {1: .8, 2: .7, 3: .1, 4: .4, 5: .9, 6: .2, 8: .8}
        self.assertEqual(list(events(vis)), [(2, 5)])
        self.assertEqual(outcome({(1, 3): 7, (5, 3): 7}, 3, vis, 2, 5), "same")
        self.assertEqual(outcome({(2, 3): 7, (5, 3): 4}, 3, vis, 2, 5), "different")
        self.assertEqual(outcome({(2, 3): 7}, 3, vis, 2, 5), "missing_after")
        self.assertEqual(outcome({}, 3, vis, 2, 5), "missing_before")

    def setUp(self):
        self.tracker = ProtectedTracker(dict(tracker=YAML.load(check_yaml("bytetrack.yaml")),
                                             weight=.25, alpha=.1))

    def step(self, x=None, feature=(1, 0), score=.95):
        rows = [[0, 0, 10, 20, .95, 0]]
        if x is not None:
            rows.append([x, 0, x+10, 20, score, 0])
        self.tracker.features = np.array([feature]*len(rows), np.float32)
        return self.tracker.update(Boxes(np.array(rows, np.float32), (50, 50)), None)

    def test_no_self_or_low_score_overlap(self):
        self.step(1, score=.12)
        np.testing.assert_array_equal(self.tracker.risk, [0, 0])
        self.assertEqual(len(overlap_risk(Boxes(np.zeros((0, 6)), (20, 20)), .25)), 0)

    def test_slow(self):
        self.step()
        self.step(5, (0, 1))
        self.assertEqual(self.tracker.states[1], "slow")
        np.testing.assert_allclose(self.tracker.memory[1], np.array([19, 1])/np.sqrt(362), rtol=1e-6)

    def test_freeze_and_resume(self):
        self.step()
        self.step(2, (0, 1))
        self.assertEqual(self.tracker.states[1], "freeze")
        np.testing.assert_array_equal(self.tracker.memory[1], [1, 0])
        self.step(feature=(0, 1))
        np.testing.assert_allclose(self.tracker.memory[1], np.array([9, 1])/np.sqrt(82), rtol=1e-6)

    def test_defer_and_recover(self):
        self.step(2)
        self.assertFalse(self.tracker.memory)
        self.step()
        self.tracker.features = np.empty((0, 2))
        self.tracker.update(Boxes(np.empty((0, 6)), (50, 50)), None)
        np.testing.assert_array_equal(self.tracker.memory[1], [1, 0])
        self.assertEqual(self.step()[0, 4], 1)

    def test_disabled(self):
        from check_replay import check
        split = "tune/MOT17-02-FRCNN"
        if not (ROOT / "runs/b1" / split / "metrics.csv").exists():
            self.skipTest("Requires B1 tune outputs")
        check("B1", split, disable_protection=True)
