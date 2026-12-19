import unittest
from types import SimpleNamespace

import numpy as np

from eval_low_score_appearance import AppearanceGatedP3


class LowScoreAppearanceTest(unittest.TestCase):
    def test_gate_rejects_inconsistent_or_missing_features_and_preserves_old_edges(self):
        tracks = [SimpleNamespace(track_id=i, mean=None, covariance=None) for i in (1, 2)]
        detections = [SimpleNamespace(idx=i, score=score, xywh=np.zeros(4))
                      for i, score in enumerate((.03, .05, .04, .11, .07))]
        kalman = SimpleNamespace(gating_distance=lambda *_args, **_kw: np.array([0., 0., 0., 20.]))
        tracker = object.__new__(AppearanceGatedP3)
        tracker.kalman_filter = kalman
        tracker.memory = {1: np.array([1., 0.])}
        tracker.features = np.array([[1., 0.], [0., 1.], [0., 0.], [0., 1.], [1., 0.]])
        costs = np.full((2, 5), .2)
        tracker.restrict_extra(costs, tracks, detections)
        np.testing.assert_array_equal(costs, [[.2, 1., 1., .2, 1.], [1., 1., 1., .2, 1.]])
