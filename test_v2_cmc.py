import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from ultralytics.engine.results import Boxes

from cmc import MIN_INLIERS, cache_cmc, estimate, warp_xyah
from tracker_v2 import TrackerConfig, make_tracker

I = np.array([[1., 0, 0], [0, 1, 0]])


def texture(seed=0, shape=(480, 640)):
    noise = np.random.default_rng(seed).random(shape) * 255
    return cv2.GaussianBlur(noise, (0, 0), 2).astype(np.uint8)


def state():
    rng = np.random.default_rng(1)
    mean = np.array([100., 50, .4, 80, 2, -1, .01, .5])
    a = rng.random((8, 8))
    return mean, a @ a.T


class WarpTest(unittest.TestCase):
    def test_identity_warp(self):
        mean, cov = state()
        m, c = warp_xyah(mean, cov, I)
        np.testing.assert_allclose(m, mean)
        np.testing.assert_allclose(c, cov)

    def test_translation(self):
        mean, cov = state()
        m, c = warp_xyah(mean, cov, np.array([[1., 0, 5], [0, 1, -3]]))
        np.testing.assert_allclose(m[:2], mean[:2] + [5, -3])
        np.testing.assert_allclose(m[2:], mean[2:])
        np.testing.assert_allclose(c, cov)

    def test_scale(self):
        mean, cov = state()
        m, c = warp_xyah(mean, cov, np.array([[2., 0, 0], [0, 2, 0]]))
        self.assertAlmostEqual(m[3], 2 * mean[3])
        self.assertAlmostEqual(m[7], 2 * mean[7])
        self.assertAlmostEqual(m[2], mean[2])
        self.assertAlmostEqual(c[3, 3], 4 * cov[3, 3])


class EstimateTest(unittest.TestCase):
    def test_estimate_shift(self):
        prev = texture()
        cur = cv2.warpAffine(prev, np.float32([[1, 0, 6], [0, 1, 4]]), prev.shape[::-1], borderMode=cv2.BORDER_REFLECT)
        H, inliers = estimate(prev, cur)
        self.assertGreaterEqual(inliers, MIN_INLIERS)
        self.assertLess(np.hypot(H[0, 2] - 6, H[1, 2] - 4), .5)
        np.testing.assert_allclose(H[:, :2], np.eye(2), atol=.01)

    def test_blank_frame_falls_back(self):
        blank = np.full((480, 640), 128, np.uint8)
        H, inliers = estimate(blank, blank)
        np.testing.assert_array_equal(H, I)
        self.assertLess(inliers, MIN_INLIERS)

    def test_first_frame_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for i in range(3):
                cv2.imwrite(str(folder / f"{i + 5:06d}.jpg"), np.dstack([texture(i)] * 3))
            out = folder / "SEQ.npz"
            cache_cmc(folder, 5, 3, out)
            with np.load(out) as z:
                self.assertEqual(z["H"].shape, (3, 2, 3))
                self.assertEqual(z["inliers"].shape, (3,))
                np.testing.assert_array_equal(z["H"][0], I)


class TrackerCmcTest(unittest.TestCase):
    def run_pan(self, cmc):
        tracker = make_tracker(TrackerConfig(cmc=cmc))
        ids = []
        for t in range(6):
            x = 60. * t  # the camera pans: a standing person moves 60 px per frame in the image
            tracker.features = np.array([[1., 0.]], np.float32)
            tracker.warp = np.array([[1., 0, 60 if t else 0], [0, 1, 0]])
            out = tracker.update(Boxes(np.array([[x, 0, x + 20, 60, .95, 0]], np.float32), (1, 1)), None)
            ids.append([int(r[4]) for r in out])
        return ids

    def test_tracker_cmc_keeps_id(self):
        self.assertEqual(self.run_pan(True), [[1]] * 6)
        self.assertNotEqual(self.run_pan(False), [[1]] * 6)


if __name__ == "__main__":
    unittest.main()
