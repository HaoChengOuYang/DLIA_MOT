import unittest
from check_replay import check, ROOT
from compare_p3 import contrasts
from run_p3 import CombinedTracker
from ultralytics.utils import YAML
from ultralytics.utils.checks import check_yaml
from ultralytics.engine.results import Boxes
import numpy as np


class CombinedTests(unittest.TestCase):
    def test_frozen_template_during_stop(self):
        cfg = dict(tracker=YAML.load(check_yaml("bytetrack.yaml")), alpha=.1, weight=.25)
        tracker = CombinedTracker(cfg)
        tracker.features = np.array([[1., 0.]], np.float32)
        box = [0, 0, 10, 20, .95, 0]
        for _ in range(9):
            tracker.update(Boxes(np.array([box], np.float32), (50, 50)), None)
        tracker.features = np.array([[0., 1.], [0., 1.]], np.float32)
        tracker.update(Boxes(np.array([box, [2, 0, 12, 20, .95, 0]], np.float32), (50, 50)), None)
        self.assertEqual(tracker.states[1], "stop/freeze")
        np.testing.assert_array_equal(tracker.memory[1], [1, 0])
        self.assertEqual(tracker.counts["joint_actions"], 1)

    def test_interaction_uses_b1(self):
        self.assertEqual(contrasts([50, 60, 62, 63, 65]), [15, 5, 3, 2, 0])
        self.assertEqual(contrasts([100, 60, 62, 63, 66])[-1], 1)

    def test_independent_switches(self):
        split = "tune/MOT17-02-FRCNN"
        for method in ("B1", "P1", "P2"):
            with self.subTest(method=method):
                if not (ROOT / "runs" / method.lower() / split / "metrics.csv").exists():
                    self.skipTest("Requires B1, P1 and P2 tune outputs")
                check(method, split, combined=True)
