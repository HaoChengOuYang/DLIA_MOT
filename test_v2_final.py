import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import replay_v2
from cache_v2 import SequenceData, save_sequence, write_manifest
from diagnostics_v2 import camera_groups, refind_precision


def gt_line(frame, pid, x):
    return f"{frame},{pid},{x},50,40,100,1,1,1.0"


def track_line(frame, tid, x):
    return f"{frame},{tid},{x:.4f},50.0000,40.0000,100.0000,0.900000,-1,-1,-1"


def write(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


LOCKS = dict(track_high=.25, new_track=.25, tau_veto=.5, tau_refind=.3, rho=2., gap=10)


def synthetic_cache(folder, names=("MOT17-02-FRCNN",), n=12, missing=()):
    raw = folder / "raw"
    seqs = {}
    rng = np.random.default_rng(0)
    for name in names:
        write(raw / name / "gt/gt.txt", [gt_line(t, p, 100 * p + t) for t in range(1, n + 1) for p in (1, 2)])
        boxes = [np.array([[100 * p + t, 50, 100 * p + t + 40, 150, .9, 0] for p in (1, 2)], np.float32)
                 for t in range(1, n + 1)]
        for t in missing:  # person 1 undetected in these frames
            boxes[t - 1] = boxes[t - 1][1:]
        feats = []
        for box in boxes:
            f = rng.normal(size=(2, 512)) + 5 * np.eye(2, 512)
            feats.append((f / np.linalg.norm(f, axis=1, keepdims=True)).astype(np.float32)[2 - len(box):])
        seqs[name] = SequenceData(name, 30, 1, boxes, feats)
        save_sequence(folder / "cache", seqs[name])
    write_manifest(folder / "cache", seqs, {"source": "unit"})
    return raw


class FinalTest(unittest.TestCase):
    def test_final_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            raw = synthetic_cache(tmp)
            with mock.patch.object(replay_v2, "MOT17", raw), mock.patch.object(replay_v2, "RESULTS", tmp / "results"):
                replay_v2.final(tmp / "cache", "unit", ["B0", "B1p"], locks=LOCKS)
                table = list(csv.DictReader((tmp / "results/unit/table.csv").open(encoding="utf-8")))
                self.assertEqual([r["row"] for r in table], ["B0", "B1′"])
                self.assertTrue((tmp / "results/unit/B1p/tracks/MOT17-02-FRCNN.txt").exists())
                self.assertEqual(json.loads((tmp / "results/unit/B1p/lengths.json").read_text()),
                                 {"MOT17-02-FRCNN": 12})
                with self.assertRaises(FileExistsError):
                    replay_v2.final(tmp / "cache", "unit", ["B1p"], locks=LOCKS)

    def patched(self, tmp, raw):
        return mock.patch.multiple(replay_v2, MOT17=raw, RESULTS=tmp / "results")

    def test_offline_keeps_online_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            raw = synthetic_cache(tmp, missing=(5, 6, 7))
            with self.patched(tmp, raw):
                table = replay_v2.final(tmp / "cache", "unit", ["B0"], locks=LOCKS, offline=True)
            online = list(csv.DictReader((tmp / "results/unit/B0/metrics.csv").open()))[-1]
            self.assertEqual(int(online["CLR_FN"]), table[0]["CLR_FN"])
            self.assertGreater(table[0]["CLR_FN"], table[1]["CLR_FN"])
            offline = list(csv.DictReader((tmp / "results/unit/B0_interp/metrics.csv").open()))[-1]
            self.assertEqual(int(offline["CLR_FN"]), table[1]["CLR_FN"])

    def test_final_preflight_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            raw = synthetic_cache(tmp)
            bad = [(["B0", "B1p"], {k: v for k, v in LOCKS.items() if k != "tau_veto"}, {}),
                   (["B0", "P3p"], {k: v for k, v in LOCKS.items() if k != "rho"}, {}),
                   (["B0"], {k: v for k, v in LOCKS.items() if k != "gap"}, dict(offline=True)),
                   (["B0", "B1p_CMC"], LOCKS, dict(cmc_dir=tmp / "no_cmc"))]
            with self.patched(tmp, raw):
                for rows, locks, extra in bad:
                    with self.subTest(rows=rows, extra=extra):
                        with self.assertRaises((ValueError, FileNotFoundError)):
                            replay_v2.final(tmp / "cache", "unit", rows, locks=locks, **extra)
                        self.assertFalse((tmp / "results/unit").exists())

    def test_selection_refuses_test_split(self):
        import calibrate
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "new" / "test"
            with self.assertRaises(ValueError):
                replay_v2.select("f2", cache)
            with self.assertRaises(ValueError):
                calibrate.calibrate_cache(cache)


class DiagnosticsTest(unittest.TestCase):
    def test_refind_precision_synthetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            seq = "MOT17-02-FRCNN"
            gt = [gt_line(t, p, 100 * p) for t in range(1, 11) for p in (1, 2, 3)]
            write(run / "gt" / seq / "gt/gt.txt", gt)
            tracks = [track_line(t, 7, 100) for t in (1, 2, 3, 8, 9, 10)]  # person 1, re-found on person 1: correct
            tracks += [track_line(t, 8, 200) for t in (1, 2, 3)]           # person 2 ...
            tracks += [track_line(t, 8, 300) for t in (8, 9, 10)]          # ... re-found on person 3: swapped
            tracks += [track_line(t, 9, 200) for t in (8, 9, 10)]          # person 2 restarts under a new ID
            tracks = sorted(tracks, key=lambda s: (int(s.split(",")[0]), int(s.split(",")[1])))
            write(run / "trackers/B1p_refind/data" / f"{seq}.txt", tracks)
            write(run / "refind.csv", ["sequence,frame,track_id", f"{seq},8,7", f"{seq},8,8"])
            result = refind_precision(run, run / "gt")
            self.assertEqual((result["total"], result["correct"], result["precision"]), (2, 1, .5))

    def test_camera_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            lengths = {}
            for name in ("MOT17-02-FRCNN", "MOT17-05-FRCNN"):
                write(run / "gt" / name / "gt/gt.txt", [gt_line(t, 1, 100) for t in range(1, 6)])
                write(run / "trackers/B0/data" / f"{name}.txt", [track_line(t, 3, 100) for t in range(1, 6)])
                lengths[name] = 5
            groups = camera_groups(run, lengths, "B0")
            self.assertEqual([g["group"] for g in groups], ["static", "moving"])
            self.assertEqual([g["frames"] for g in groups], [5, 5])
            self.assertTrue(all(g["HOTA"] == 100 for g in groups))


    def test_visibility_layout(self):
        from diagnostics_v2 import visibility
        with tempfile.TemporaryDirectory() as tmp:
            tag = Path(tmp)
            name = "MOT17-02-FRCNN"
            vis = [1., 1., .1, .1, 1., 1.]
            write(tag / "B0/gt" / name / "gt/gt.txt", [f"{t},1,100,50,40,100,1,1,{v}" for t, v in enumerate(vis, 1)])
            (tag / "B0/lengths.json").write_text(json.dumps({name: 6}))
            for row, ids in (("B0", [3, 3, 3, 3, 4, 4]), ("P3p", [3] * 6)):
                write(tag / row / "tracks" / f"{name}.txt", [track_line(t, i, 100) for t, i in enumerate(ids, 1)])
            visibility(tag, ["B0", "P3p"])
            rows = {r["method"]: r for r in csv.DictReader((tag / "recovery/recovery.csv").open())}
            self.assertEqual((rows["B0"]["different"], rows["P3p"]["same"]), ("1", "1"))


if __name__ == "__main__":
    unittest.main()
