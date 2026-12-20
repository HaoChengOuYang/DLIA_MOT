import json
import unittest

import numpy as np
from run_b1 import ROOT, ReIDTracker, Boxes
from ultralytics.utils import YAML
from ultralytics.utils.checks import check_yaml


class TestReID(unittest.TestCase):
    def setUp(self):
        self.base = ROOT / "runs/b0/tune/MOT17-02-FRCNN"
        config = YAML.load(check_yaml("bytetrack.yaml"))
        self.tracker = ReIDTracker(config, .25, .1)

    def step(self, score, feature):
        self.tracker.features = np.array([feature], np.float32)
        boxes = Boxes(np.array([[1, 2, 10, 20, score, 0]], np.float32), (100, 100))
        return self.tracker.update(boxes, None)

    def test_memory(self):
        self.step(.95, [1, 0])
        self.step(.15, [0, 1])
        np.testing.assert_array_equal(self.tracker.memory[1], [1, 0])
        self.step(.95, [0, 1])
        np.testing.assert_allclose(self.tracker.memory[1], np.array([9, 1])/np.sqrt(82), rtol=1e-6)

    def test_appearance_breaks_tie(self):
        self.step(.95, [1, 0])
        self.tracker.features = np.array([[0, 1], [1, 0]], np.float32)
        boxes = Boxes(np.array([[1, 2, 10, 20, .95, 0]]*2, np.float32), (100, 100))
        result = self.tracker.update(boxes, None)
        self.assertEqual(result[0, -1], 1)

    def test_zero_weight(self):
        if not (self.base / "metrics.csv").exists():
            self.skipTest("Run the B0 tune smoke test first")
        self.tracker.weight = 0
        output = []
        for i, line in enumerate((self.base/"detections/MOT17-02-FRCNN.jsonl").read_text().splitlines(), 1):
            boxes = Boxes(np.asarray(json.loads(line)["xyxy_conf_cls"], np.float32), (1080, 1920))
            self.tracker.features = np.zeros((len(boxes), 2))
            for x, y, r, b, tid, score, *_ in self.tracker.update(boxes, None):
                output.append(f"{i},{int(tid)},{x:.4f},{y:.4f},{r-x:.4f},{b-y:.4f},{score:.6f},-1,-1,-1")
        expected = (self.base/"trackers/B0/data/MOT17-02-FRCNN.txt").read_text().splitlines()
        self.assertEqual(output, expected)
