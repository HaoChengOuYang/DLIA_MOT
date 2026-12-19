import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from eval_tile_fusion import Gate, supplement, text_digest


class TileFusionTests(unittest.TestCase):
    def test_preserves_primary_rows_and_filters_supplements(self):
        full = np.array([[0, 0, 100, 150, .20, 0], [150, 0, 170, 40, .60, 0]])
        tiles = np.array([
            [15, 10, 30, 40, .99, 0],   # Contained in a primary box, despite low IoU.
            [150, 0, 171, 40, .99, 0],  # Duplicates the second primary box.
            [200, 0, 213, 64, .99, 0],  # Exactly 64 px is outside the small subset.
            [210, 0, 220, 30, .44, 0],  # Below the score cutoff.
            [280, 0, 280, 20, .99, 0],  # Empty box.
            [230, 0, 240, 30, .70, 0],
            [255, 0, 270, 40, .80, 0],
        ])
        result = supplement(full, tiles, Gate(.45, .35), 3)
        np.testing.assert_array_equal(result[:2], full)
        np.testing.assert_allclose(result[2:], tiles[-1:])
        np.testing.assert_array_equal(supplement(full, tiles, Gate(.45, .35), 2), full)

    def test_overlap_cutoff_changes_acceptance_without_replacing_primary(self):
        full = np.array([[0, 0, 20, 40, .80, 0]])
        tiled = np.array([[10, 0, 30, 40, .90, 0]])
        np.testing.assert_array_equal(supplement(full, tiled, Gate(.45, .20), 300), full)
        np.testing.assert_allclose(supplement(full, tiled, Gate(.45, .35), 300), np.vstack((full, tiled)))

    def test_text_provenance_survives_checkout_line_endings(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "tune.csv"
            path.write_bytes(b"threshold,recall\r\n.45,52\r\n")
            original = text_digest(path)
            path.write_bytes(b"threshold,recall\n.45,52\n")
            self.assertEqual(text_digest(path), original)
