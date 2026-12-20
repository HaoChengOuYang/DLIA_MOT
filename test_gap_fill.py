import unittest

import numpy as np

from interpolate import interpolate_rows


class GapFillTests(unittest.TestCase):
    def test_inclusive_cap_preserves_observations_and_track_ids(self):
        rows = np.array([
            [10, 7, 6, 16, 26, 36, 0.8, -1, -1, -1],
            [1, 7, 0, 10, 20, 30, 0.9, -1, -1, -1],
            [3, 8, 0, 20, 10, 30, 0.7, -1, -1, -1],
            [5, 7, 4, 14, 24, 34, 0.6, -1, -1, -1],
        ])
        self.assertEqual(len(interpolate_rows(rows, 1)), 4)
        by_key = {tuple(r[:2]): r for r in interpolate_rows(rows, 3)}
        self.assertEqual(set(by_key), {(1, 7), (2, 7), (3, 7), (4, 7), (5, 7), (10, 7), (3, 8)})
        for row in rows:
            np.testing.assert_array_equal(by_key[tuple(row[:2])], row)
        np.testing.assert_allclose(by_key[3, 7][2:7], [2, 12, 22, 32, 0.6])
        self.assertEqual(len(interpolate_rows(rows, 5)), 11)

    def test_empty_tracks_stay_empty(self):
        self.assertEqual(interpolate_rows([], 5).shape, (0, 10))


if __name__ == '__main__':
    unittest.main()
