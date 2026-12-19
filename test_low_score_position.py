import unittest
from types import SimpleNamespace

import numpy as np
from ultralytics.trackers.utils.kalman_filter import KalmanFilterXYAH

from eval_low_score_position import restrict_costs


class LowScorePositionTest(unittest.TestCase):
    def test_gate_changes_only_eligible_low_score_edges_for_each_track(self):
        tracks = [SimpleNamespace(mean=np.array([x, 0, 1, 20, 0, 0, 0, 0], dtype=float),
                                  covariance=np.eye(8)) for x in (0, 10)]
        detections = [SimpleNamespace(score=score, xywh=np.array([x, 0, 20, 20], dtype=float))
                      for score, x in ((.03, 1), (.03, 9), (.12, 30), (.02, 30))]
        costs = np.array([[.2, .2, .3, .7], [.2, .2, .3, .7]])
        restrict_costs(costs, tracks, detections, KalmanFilterXYAH())
        np.testing.assert_array_equal(costs, [[.2, 1., .3, .7], [1., .2, .3, .7]])
