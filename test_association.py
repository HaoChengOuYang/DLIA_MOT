import unittest
import numpy as np
from run_b1 import association_cost


class AssociationTests(unittest.TestCase):
    def test_gating_prevents_threshold_crossing(self):
        base = np.array([.7, .9])
        app = np.array([.1, .1])
        old = association_cost(base, app, .25, "original", .8)
        new = association_cost(base, app, .25, "gated", .8)
        self.assertLess(old[1], .8)
        self.assertEqual(new[1], .9)
        self.assertEqual(new[0], old[0])

    def test_center_and_penalty(self):
        app = np.array([.1, .2, .3])
        base = np.full(3, .7)
        np.testing.assert_allclose(association_cost(base, app, .4, "centered", .8), [.66, .7, .74])
        np.testing.assert_allclose(association_cost(base, app, .4, "penalty", .8), [.7, .7, .74])

    def test_zero_weight(self):
        for policy in ("original", "gated", "centered", "penalty"):
            base = np.array([.3, .9])
            np.testing.assert_array_equal(association_cost(base, base, 0, policy, .8), base)
