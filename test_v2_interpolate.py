import unittest

import numpy as np

from interpolate import interpolate_rows
from tracker_v2 import RefindConfig, VARIANTS, config_for


def row(frame, tid, x, score=.9):
    return [frame, tid, x, 10, 20, 40, score, -1, -1, -1]


class InterpolateTest(unittest.TestCase):
    def test_fill_gap(self):
        out = interpolate_rows(np.array([row(1, 1, 0, .8), row(4, 1, 30, .6)]), max_gap=2)
        np.testing.assert_array_equal(out[:, 0], [1, 2, 3, 4])
        np.testing.assert_allclose(out[:, 2], [0, 10, 20, 30])
        np.testing.assert_allclose(out[1:3, 6], [.6, .6])

    def test_gap_too_long(self):
        out = interpolate_rows(np.array([row(1, 1, 0), row(5, 1, 40)]), max_gap=2)
        np.testing.assert_array_equal(out[:, 0], [1, 5])

    def test_ids_independent(self):
        rows = np.array([row(1, 1, 0), row(1, 2, 100), row(3, 1, 20), row(2, 2, 110), row(4, 2, 130)])
        out = interpolate_rows(rows, max_gap=5)
        got = {(int(f), int(i)): x for f, i, x in out[:, :3]}
        self.assertEqual(got[2, 1], 10)
        self.assertEqual(got[3, 2], 120)
        self.assertEqual(len(out), 7)
        self.assertTrue(np.all(np.diff(out[:, 0] * 1000 + out[:, 1]) > 0))

    def test_empty(self):
        self.assertEqual(interpolate_rows(np.zeros((0, 10)), 10).shape, (0, 10))


class VariantTest(unittest.TestCase):
    LOCKS = dict(track_high=.35, new_track=.45, tau_veto=.4, tau_refind=.2, rho=2.)

    def test_rows(self):
        self.assertEqual(list(VARIANTS), ["B0", "B1p", "P1", "B1p_CMC", "P1p", "P2", "B1p_refind", "P2p",
                                          "B1p_CMC_refind", "P3p"])

    def test_config_for(self):
        b0, p3 = config_for("B0", self.LOCKS), config_for("P3p", self.LOCKS)
        self.assertFalse(b0.reid)
        self.assertEqual((b0.track_high, b0.new_track), (.35, .45))
        self.assertTrue(p3.cmc and p3.motion and p3.protection)
        self.assertEqual(p3.veto, .4)
        self.assertEqual(p3.refind, RefindConfig(tau=.2, rho=2.))
        p2 = config_for("P2", self.LOCKS)
        self.assertEqual((p2.veto, p2.refind, p2.cmc), (.4, None, False))



class SelectionTest(unittest.TestCase):
    def test_choose_tiebreak(self):
        from replay_v2 import choose
        rows = [dict(k=1, HOTA=50., IDF1=60., IDSW=10), dict(k=2, HOTA=50., IDF1=61., IDSW=30),
                dict(k=3, HOTA=50., IDF1=61., IDSW=20), dict(k=4, HOTA=49.9, IDF1=70., IDSW=1)]
        self.assertEqual(choose(rows)["k"], 3)

    def test_f2_grid(self):
        from replay_v2 import F2_GRID
        self.assertEqual(len(F2_GRID), 12)
        self.assertIn((.55, .75), F2_GRID)
        self.assertNotIn((.55, .85), F2_GRID)
        self.assertTrue(all(.25 <= h <= n <= .75 for h, n in F2_GRID))



class ReplaySmokeTest(unittest.TestCase):
    def test_run_end_to_end(self):
        """Synthetic cache + GT through run(): tracks, GT, TrackEval and the row dict all come out."""
        import tempfile
        from pathlib import Path
        from unittest import mock
        import replay_v2
        from cache_v2 import SequenceData, save_sequence, write_manifest
        from tracker_v2 import TrackerConfig
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            name, first, n = "MOT17-02-FRCNN", 11, 30
            gt, boxes, feats = [], [], []
            for t in range(n):
                fb, ff = [], []
                for pid in (1, 2):
                    x, y = 100. * pid + 2 * t, 50.
                    gt.append(f"{first + t},{pid},{x},{y},40,100,1,1,1.0")
                    fb.append([x, y, x + 40, y + 100, .9, 0])
                    f = rng.normal(size=512) + 5 * (np.arange(512) == pid)
                    ff.append(f / np.linalg.norm(f))
                boxes.append(np.array(fb, np.float32))
                feats.append(np.array(ff, np.float32))
            (tmp / "raw" / name / "gt").mkdir(parents=True)
            (tmp / "raw" / name / "gt/gt.txt").write_text("\n".join(gt) + "\n")
            seq = SequenceData(name, 30, first, boxes, feats)
            save_sequence(tmp / "cache", seq)
            write_manifest(tmp / "cache", {name: seq}, {"source": "unit"})
            with mock.patch.object(replay_v2, "MOT17", tmp / "raw"):
                row = replay_v2.run(tmp / "cache", "B1p", TrackerConfig(), tmp / "out", "tune")
            self.assertGreater(row["HOTA"], 90)
            self.assertEqual(row["IDSW"], 0)
            self.assertEqual(row["refinds"], 0)
            lines = (tmp / "out/trackers/B1p/data" / f"{name}.txt").read_text().splitlines()
            self.assertEqual(len(lines), 2 * n)
            self.assertEqual(lines[0].split(",")[0], "1")


if __name__ == "__main__":
    unittest.main()
