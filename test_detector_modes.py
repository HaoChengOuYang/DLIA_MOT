import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from benchmark_tracking import detect_frame
from summarize_detector_modes import METHODS, MODES, REPEATS, summarize


class _FakeBoxes:
    def __init__(self, data):
        self.data = np.asarray(data, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self


class _FakeDetector:
    def __init__(self, by_size):
        self.by_size = by_size
        self.calls = []

    def predict(self, image, **kwargs):
        size = kwargs["imgsz"]
        self.calls.append((size, kwargs))
        return [SimpleNamespace(boxes=_FakeBoxes(self.by_size[size]))]


class DetectorModeBenchmarkTests(unittest.TestCase):
    def test_detect_frame_single_and_multiscale(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        opts = {"conf": 0.1, "iou": 0.7, "classes": [0], "max_det": 2}
        det640 = [[1, 1, 21, 21, 0.55, 0], [50, 50, 70, 70, 0.65, 0]]
        det960 = [[2, 1, 22, 21, 0.80, 0]]
        detector = _FakeDetector({640: det640, 960: det960})

        boxes640, nms640 = detect_frame(detector, image, "global640", opts)
        self.assertEqual([c[0] for c in detector.calls], [640])
        self.assertEqual(nms640, 0.0)
        np.testing.assert_array_equal(boxes640.data, np.asarray(det640, dtype=np.float32))

        detector.calls.clear()
        boxes960, nms960 = detect_frame(detector, image, "global960", opts)
        self.assertEqual([c[0] for c in detector.calls], [960])
        self.assertEqual(nms960, 0.0)
        np.testing.assert_array_equal(boxes960.data, np.asarray(det960, dtype=np.float32))

        detector.calls.clear()
        boxes_ms, nms_ms = detect_frame(detector, image, "multiscale", opts)
        self.assertEqual([c[0] for c in detector.calls], [640, 960])
        self.assertGreaterEqual(nms_ms, 0.0)
        expected = np.asarray([det960[0], det640[1]], dtype=np.float32)
        np.testing.assert_array_equal(boxes_ms.data, expected)

    def test_summarize_aggregates_and_validates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            perf = root / "performance"
            perf.mkdir()
            mot17_csv = root / "mot17.csv"
            with mot17_csv.open("w", newline="") as stream:
                w = csv.DictWriter(stream, fieldnames=["dataset", "mode", "method", "sequence", "frames", "HOTA", "IDF1", "MOTA", "IDSW"])
                w.writeheader()
                for mode in MODES:
                    for method in METHODS:
                        w.writerow({"dataset": "MOT17", "mode": mode, "method": method, "sequence": "COMBINED_SEQ",
                                    "frames": 2659, "HOTA": 49.0, "IDF1": 58.0, "MOTA": 45.0, "IDSW": 550})

            def write_runs(corrupt_det=False, b0_gap=0.0):
                for mode in MODES:
                    for method in METHODS:
                        for repeat in REPEATS:
                            p = perf / f"{mode}_{method}_{repeat}.csv"
                            with p.open("w", newline="") as stream:
                                fields = ["mode", "method", "repeat", "sequence", "frame",
                                          "decode_ms", "yolo_ms", "osnet_ms", "tracking_ms", "total_ms",
                                          "detections", "tracks", "peak_allocated_mib", "peak_reserved_mib", "nms_ms"]
                                w = csv.DictWriter(stream, fieldnames=fields)
                                w.writeheader()
                                for i in range(240):
                                    det_count = 10 + (1 if (corrupt_det and mode == "global960" and method == "P3" and i == 0) else 0)
                                    total = (20.0 + b0_gap) if method == "B0" else 100.0
                                    osnet = 0.0 if method == "B0" else 80.0
                                    w.writerow({
                                        "mode": mode, "method": method, "repeat": repeat, "sequence": "MOT17-02-FRCNN",
                                        "frame": 301 + i, "decode_ms": 5.0, "yolo_ms": 10.0, "osnet_ms": osnet,
                                        "tracking_ms": 5.0, "total_ms": total, "detections": det_count, "tracks": 8,
                                        "peak_allocated_mib": 100.0 + repeat, "peak_reserved_mib": 200.0 + repeat,
                                        "nms_ms": 1.5 if mode == "multiscale" else 0.0,
                                    })

            write_runs(corrupt_det=False)
            summary = summarize(perf, mot17_csv, root / "missing_mot20.csv")
            self.assertEqual(len(summary), 6)
            b0_row = next(r for r in summary if r["mode"] == "global640" and r["method"] == "B0")
            self.assertEqual(b0_row["fps"], 50.0)
            self.assertEqual(b0_row["peak_allocated_mib"], 103.0)
            self.assertEqual(b0_row["MOT17_HOTA"], "49.0")
            self.assertEqual(b0_row["MOT20_HOTA"], "")

            write_runs(corrupt_det=True)
            with self.assertRaises(ValueError):
                summarize(perf, mot17_csv, root / "missing_mot20.csv")

            write_runs(b0_gap=0.002)
            self.assertEqual(len(summarize(perf, mot17_csv, root / "missing_mot20.csv")), 6)

            write_runs(b0_gap=1.0)
            with self.assertRaises(ValueError):
                summarize(perf, mot17_csv, root / "missing_mot20.csv")
