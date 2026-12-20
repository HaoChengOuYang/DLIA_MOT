import unittest

import numpy as np

from refind import RefindTracker, unambiguous_pairs
from run_b1 import Boxes


class RefindTests(unittest.TestCase):
    def test_ambiguous_or_out_of_gate_pairs_are_rejected(self):
        self.assertEqual(list(unambiguous_pairs(np.array([[0.06], [0.08]]), 0.15, 0.05)), [])
        self.assertEqual(list(unambiguous_pairs(np.array([[np.inf, 0.21]]), 0.15, 0.05)), [])
        self.assertEqual(list(unambiguous_pairs(np.array([[0.06, 0.14], [np.inf, 0.03]]),
                                                0.15, 0.05)), [(0, 0), (1, 1)])

    def test_lost_id_reactivates_only_for_matching_appearance(self):
        for reappearance_feature in (0, 1):
            with self.subTest(reappearance_feature=reappearance_feature):
                tracker = RefindTracker(
                    dict(tracker=dict(track_high_thresh=0.45, track_low_thresh=0.1,
                                      new_track_thresh=0.45, match_thresh=0.8,
                                      track_buffer=30, fuse_score=True), weight=0.15, alpha=0.1),
                    0.15, radius=1.25, margin=0.05, height_ratio=(0.67, 1.5), min_missing=2)

                def update(x=None, feature=0):
                    rows = [] if x is None else [[x, 0, x + 20, 100, 0.9, 0]]
                    tracker.features = np.zeros((len(rows), 512), dtype=np.float32)
                    if rows:
                        tracker.features[0, feature] = 1
                    return tracker.update(Boxes(np.array(rows, dtype=np.float32).reshape(-1, 6), (100, 150)), None)

                original = int(update(0)[0, 4])
                update()
                update()
                returned = update(60, reappearance_feature)
                if reappearance_feature == 0:
                    self.assertEqual(list(returned[:, 4]), [original])
                    self.assertEqual(tracker.events[0]["missing_frames"], 2)
                    self.assertFalse(tracker.lost_stracks)
                else:
                    self.assertEqual(len(returned), 0)
                    self.assertFalse(tracker.events)
                    self.assertNotEqual(int(update(60, reappearance_feature)[0, 4]), original)
