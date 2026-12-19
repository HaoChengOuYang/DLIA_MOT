import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

from eval_b0 import evaluate


class BaselineTests(unittest.TestCase):
    def test_identity(self):
        name = "MOT17-02-FRCNN"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            gt = root / "gt" / name / "gt/gt.txt"
            pred = root / "trackers/B0/data" / (name + ".txt")
            gt.parent.mkdir(parents=True)
            pred.parent.mkdir(parents=True)
            gt.write_text("1,1,10,10,50,80,1,1,1\n2,1,10,10,50,80,1,1,1\n")
            for second in (1, 2):
                pred.write_text(f"1,1,10,10,50,80,1,-1,-1,-1\n2,{second},10,10,50,80,1,-1,-1,-1\n")
                row = evaluate(root, {name: 2})[-1]
                self.assertEqual(row["IDSW"], second - 1)
                self.assertEqual(row["IDF1"], 100 / second)
                self.assertEqual(row["MOTA"], 100 / second)
                if second == 1:
                    self.assertEqual(row["HOTA"], 100)

    def test_boundaries(self):
        from run_b0 import bounds, prepare_gt
        self.assertEqual(bounds(601, "tune"), (241, 300))
        self.assertEqual(bounds(601, "test"), (301, 601))
        with TemporaryDirectory() as tmp:
            source, dest = Path(tmp) / "gt.txt", Path(tmp) / "trim.txt"
            source.write_text("300,4,a\n301,5,b\n601,5,c\n602,5,d\n")
            prepare_gt(source, dest, 301, 601)
            self.assertEqual(dest.read_text(), "1,5,b\n301,5,c\n")


if __name__ == "__main__":
    unittest.main()
