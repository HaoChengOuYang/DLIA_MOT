import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cache_v2 import (SequenceData, convert_exp_h, convert_old_mot17, digest, load_split, save_sequence,
                      write_manifest)

OLD_TUNE = Path("runs/b0/tune/all/detections")
EXP_H_WEIGHTS = "5928ae237650794c48b2f3fcfb279032a22a7ccaaecd34f20f2652d09b9cd993"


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

    def exp_h_release(self, tmp, frames, weights=EXP_H_WEIGHTS):
        """One 10-frame sequence (test half = frames 6-10) in the layout of the release zip."""
        name, mot17 = "MOT17-05-FRCNN", Path(tmp) / "mot17"
        (mot17 / name).mkdir(parents=True)
        (mot17 / name / "seqinfo.ini").write_text(
            "[Sequence]\nframeRate=14\nseqLength=10\nimWidth=640\nimHeight=480\n")
        source = Path(tmp) / "exp_h/test_cache_m_1280"
        rng = np.random.default_rng(1)
        boxes = [rng.random((k % 3, 6), dtype=np.float32) for k in range(frames)]
        feats = [rng.random((len(b), 512), dtype=np.float32) for b in boxes]
        save_sequence(source, SequenceData(name, 0, 0, boxes, feats))
        (source / "ready.json").write_text(json.dumps({"weights_sha256": weights, "imgsz": 1280}))
        return name, dict(source=Path(tmp) / "exp_h", mot17=mot17, names=[name]), boxes

    def test_convert_exp_h_adds_real_fps_and_first_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            name, args, boxes = self.exp_h_release(tmp, 5)
            out = convert_exp_h("test", Path(tmp) / "out", **args)
            seq = load_split(out)[name]
            self.assertEqual((seq.fps, seq.first, len(seq.boxes)), (14, 6, 5))
            for a, b in zip(seq.boxes, boxes):
                np.testing.assert_array_equal(a, b)
            self.assertEqual(digest(out / f"{name}.npz"),
                             digest(args["source"] / "test_cache_m_1280" / f"{name}.npz"))

    def test_convert_exp_h_rejects_wrong_length_or_weights(self):
        for frames, weights in ((4, EXP_H_WEIGHTS), (5, "0" * 64)):
            with self.subTest(frames=frames), tempfile.TemporaryDirectory() as tmp:
                _, args, _ = self.exp_h_release(tmp, frames, weights)
                with self.assertRaises(ValueError):
                    convert_exp_h("test", Path(tmp) / "out", **args)


if __name__ == "__main__":
    unittest.main()
