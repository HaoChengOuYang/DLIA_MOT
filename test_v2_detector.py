import unittest

import numpy as np

from detector_v2 import score_frame


def gt(*rows):
    """rows of (x, y, w, h, flag, cls) -> MOT gt rows."""
    return np.array([[1, i + 1, x, y, w, h, f, c, 1.] for i, (x, y, w, h, f, c) in enumerate(rows)], float)


def det(*boxes):
    return np.array([[x, y, x + w, y + h, .9, 0] for x, y, w, h in boxes], np.float32).reshape(-1, 6)


class ScoreFrameTest(unittest.TestCase):
    def test_static_person_detection_ignored(self):
        self.assertEqual(score_frame(gt((10, 10, 20, 40, 0, 7)), det((10, 10, 20, 40))), (0, 0, 1))

    def test_tp_fp(self):
        self.assertEqual(score_frame(gt((10, 10, 20, 40, 1, 1)), det((10, 10, 20, 40), (200, 200, 20, 40))),
                         (1, 1, 0))

    def test_flag0_pedestrian_ignored_not_tp(self):
        self.assertEqual(score_frame(gt((10, 10, 20, 40, 0, 1)), det((10, 10, 20, 40))), (0, 0, 1))

    def test_low_iou_is_fp(self):
        self.assertEqual(score_frame(gt((10, 10, 20, 40, 1, 1)), det((25, 10, 20, 40))), (0, 1, 0))

    def test_empty_frame(self):
        self.assertEqual(score_frame(np.zeros((0, 9)), det()), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
