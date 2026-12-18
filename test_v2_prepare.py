import tempfile
import unittest
from pathlib import Path

from prepare_v2 import crowdhuman_lines, load_gt_boxes_v2


def gt_file(rows):
    tmp = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
    tmp.write("\n".join(",".join(map(str, r)) for r in rows) + "\n")
    tmp.close()
    return Path(tmp.name)


class Mot17LabelTest(unittest.TestCase):
    def test_static_person_kept(self):
        path = gt_file([[1, 5, 10, 10, 20, 40, 0, 7, 1.0]])
        self.assertEqual(len(load_gt_boxes_v2(path, 100, 100)[1]), 1)

    def test_distractor_dropped(self):
        path = gt_file([[1, 5, 10, 10, 20, 40, 0, 8, 1.0], [1, 6, 10, 10, 20, 40, 0, 12, 1.0]])
        self.assertEqual(load_gt_boxes_v2(path, 100, 100).get(1, []), [])


class CrowdHumanTest(unittest.TestCase):
    def test_fbox_clipped(self):
        record = {"gtboxes": [{"tag": "person", "fbox": [-10, 10, 50, 40], "vbox": [0, 10, 10, 10],
                               "extra": {"ignore": 0}}]}
        (line,) = crowdhuman_lines(record, 100, 100)
        cls, xc, yc, w, h = line.split()
        self.assertEqual(cls, "0")
        self.assertAlmostEqual(float(w), 0.40)
        self.assertAlmostEqual(float(xc), 0.20)
        self.assertAlmostEqual(float(h), 0.40)

    def test_mask_and_ignore_dropped(self):
        record = {"gtboxes": [
            {"tag": "mask", "fbox": [10, 10, 20, 40], "extra": {"ignore": 1}},
            {"tag": "person", "fbox": [10, 10, 20, 40], "extra": {"ignore": 1}},
            {"tag": "person", "fbox": [50, 10, 20, 40], "extra": {}},
        ]}
        self.assertEqual(len(crowdhuman_lines(record, 100, 100)), 1)


if __name__ == "__main__":
    unittest.main()
