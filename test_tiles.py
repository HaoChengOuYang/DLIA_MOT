import unittest

import numpy as np

from eval_tiles import CANDIDATES, Mode, grid, recall_counts, stitch


class TileTests(unittest.TestCase):
    def test_grids_cover_odd_sized_frames_and_vary_overlap(self):
        for mode in CANDIDATES:
            with self.subTest(mode=mode):
                coverage = np.zeros((121, 203), dtype=bool)
                for x, y, r, b in grid(203, 121, mode):
                    coverage[y:b, x:r] = True
                self.assertTrue(coverage.all())
        self.assertNotEqual(grid(203, 121, CANDIDATES[0]), grid(203, 121, CANDIDATES[1]))

    def test_stitch_translates_and_merges_duplicates(self):
        mode = Mode(2, 1, 0.25, 768)
        regions = grid(140, 100, mode)
        left = np.array([[65, 12, 72, 45, .91, 0], [0, 10, 10, 30, .85, 0]], dtype=np.float32)
        x = regions[1][0]
        right = np.array([[65 - x, 12, 72 - x, 45, .82, 0],
                          [0, 60, 8, 80, .8, 0]], dtype=np.float32)
        result = stitch((left, right), regions, 140, 100, 100)
        self.assertEqual(result.shape, (2, 6))
        np.testing.assert_allclose(result[:, 0], [65, 0])

    def test_recall_uses_one_match_and_original_box_height(self):
        gt = [[1, 1, 0, 0, 20, 63, 1, 1, 1], [1, 2, 60, 0, 20, 64, 1, 1, 1]]
        detections = np.array([[0, 0, 20, 63, .9, 0], [0, 0, 20, 63, .8, 0],
                               [60, 0, 80, 64, .4, 0]])
        self.assertEqual(recall_counts(gt, detections, .45), (1, 1, 2, 1, 2))
