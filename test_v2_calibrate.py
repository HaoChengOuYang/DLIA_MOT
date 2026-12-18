import unittest

import numpy as np

from cache_v2 import SequenceData
from calibrate import gt_matches, pairs, thresholds

E1, E2 = np.array([1., 0.], np.float32), np.array([.6, .8], np.float32)


def seq_of(frames):
    """frames: list of lists of (gt_id, feature); detections are not needed by pairs()."""
    feats = [np.array([f for _, f in fr], np.float32).reshape(-1, 2) for fr in frames]
    matches = [{j: g for j, (g, _) in enumerate(fr)} for fr in frames]
    boxes = [np.zeros((len(f), 6), np.float32) for f in feats]
    return SequenceData("SEQ", 30, 1, boxes, feats), matches


class PairsTest(unittest.TestCase):
    def test_pairs_synthetic(self):
        seq, matches = seq_of([[(1, E1), (2, E2)]] * 10)
        p = pairs(seq, matches)
        self.assertEqual(len(p["veto_pos"]), 18)
        np.testing.assert_allclose(p["veto_pos"], 0, atol=1e-6)
        self.assertEqual(len(p["neg"]), 18)
        np.testing.assert_allclose(p["neg"], 1 - E1 @ E2, atol=1e-6)
        self.assertEqual(len(p["refind_pos"]), 0)

    def test_gap_pair(self):
        frames = [[(1, E1), (2, E2)]] * 3 + [[(2, E2)]] * 6 + [[(1, E1), (2, E2)]]
        p = pairs(*seq_of(frames))
        self.assertEqual(len(p["refind_pos"]), 1)

    def test_empty(self):
        p = pairs(*seq_of([[], [(1, E1)], []]))
        self.assertEqual([len(p[k]) for k in ("veto_pos", "refind_pos", "neg")], [0, 0, 0])

    def test_thresholds(self):
        t = thresholds(dict(veto_pos=np.linspace(0, 1, 101), refind_pos=np.array([.1, .5]),
                            neg=np.linspace(0, 1, 101)))
        self.assertAlmostEqual(t["tau_veto"], .99)
        self.assertAlmostEqual(t["tau_refind"], .01)
        self.assertAlmostEqual(t["refind_pos_accept"], 0.)
        self.assertEqual(t["counts"], dict(veto_pos=101, refind_pos=2, neg=101))


class GtMatchTest(unittest.TestCase):
    def test_gt_matches(self):
        boxes = [np.array([[10, 10, 30, 50, .9, 0], [100, 10, 120, 50, .9, 0], [200, 10, 220, 50, .9, 0]],
                          np.float32)]
        feats = [np.array([[1, 0], [1, 0], [0, 0]], np.float32)]
        seq = SequenceData("SEQ", 30, 7, boxes, feats)
        gt = {7: np.array([[7, 4, 10, 10, 20, 40, 1, 1, 1.], [7, 5, 100, 10, 20, 40, 0, 7, 1.],
                           [7, 6, 200, 10, 20, 40, 1, 1, 1.]])}
        self.assertEqual(gt_matches(seq, gt), [{0: 4}])


if __name__ == "__main__":
    unittest.main()
