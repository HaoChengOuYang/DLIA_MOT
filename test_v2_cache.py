import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cache_v2 import SequenceData, convert_old_mot17, load_split, save_sequence, write_manifest

OLD_TUNE = Path("runs/b0/tune/all/detections")


def synthetic(name="SEQ-A"):
    rng = np.random.default_rng(0)
    boxes = [rng.random((3, 6), dtype=np.float32), np.zeros((0, 6), np.float32),
             rng.random((2, 6), dtype=np.float32)]
    feats = [rng.random((len(b), 512), dtype=np.float32) for b in boxes]
    return SequenceData(name=name, fps=14, first=421, boxes=boxes, feats=feats)


class CacheTest(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            seq = synthetic()
            save_sequence(Path(tmp), seq)
            write_manifest(Path(tmp), {seq.name: seq}, {"source": "unit"})
            loaded = load_split(Path(tmp))[seq.name]
            self.assertEqual((loaded.fps, loaded.first), (14, 421))
            self.assertEqual(len(loaded.boxes), 3)
            self.assertEqual(loaded.boxes[1].shape, (0, 6))
            self.assertEqual(loaded.feats[1].shape, (0, 512))
            for a, b in zip(seq.boxes + seq.feats, loaded.boxes + loaded.feats):
                np.testing.assert_array_equal(a, b)

    def test_hash_mismatch_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            seq = synthetic()
            save_sequence(Path(tmp), seq)
            write_manifest(Path(tmp), {seq.name: seq}, {})
            path = Path(tmp) / f"{seq.name}.npz"
            data = bytearray(path.read_bytes())
            data[len(data) // 2] ^= 0xFF
            path.write_bytes(bytes(data))
            with self.assertRaises(ValueError):
                load_split(Path(tmp))

    @unittest.skipUnless(OLD_TUNE.exists(), "old 640 tune cache not present")
    def test_convert_old_mot17_matches_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = load_split(convert_old_mot17("tune", Path(tmp)))
            self.assertEqual(sum(len(s.boxes) for s in data.values()), 532)
            self.assertEqual(data["MOT17-05-FRCNN"].fps, 14)
            for name, seq in data.items():
                rows = [json.loads(x) for x in (OLD_TUNE / f"{name}.jsonl").read_text().splitlines()]
                self.assertEqual(seq.first, rows[0]["frame"])
                for boxes, row in zip(seq.boxes, rows):
                    expected = np.asarray(row["xyxy_conf_cls"], np.float32).reshape(-1, 6)
                    np.testing.assert_array_equal(boxes, expected)


if __name__ == "__main__":
    unittest.main()
