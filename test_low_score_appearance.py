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

    def test_configured_cosine_changes_only_extra_pairs(self):
        tracker = object.__new__(AppearanceGatedP3)
        tracker.kalman_filter = SimpleNamespace(gating_distance=lambda *args, **kw: np.zeros(1))
        tracker.memory = {1: np.array([1., 0.])}
        tracker.features = np.array([[.78, np.sqrt(1 - .78**2)], [.78, np.sqrt(1 - .78**2)]])
        tracks = [SimpleNamespace(track_id=1, mean=None, covariance=None)]
        detections = [SimpleNamespace(idx=i, score=score, xywh=np.zeros(4))
                      for i, score in enumerate((.05, .11))]
        for cutoff, expected in ((.75, .2), (.80, 1.)):
            tracker.min_cosine = cutoff
            costs = np.array([[.2, .2]])
            tracker.restrict_extra(costs, tracks, detections)
            np.testing.assert_array_equal(costs, [[expected, .2]])
