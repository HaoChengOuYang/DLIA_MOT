import json
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from fast_reid import ConditionalCombinedTracker, FastEncoder, fast_tracker_for
from run_b1 import Boxes, Encoder
from track20 import tracker_for


class FastReIDTests(unittest.TestCase):
    def test_fast_encoder_parity_and_buckets(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        image = cv2.imread("data/raw/MOT17/train/MOT17-02-FRCNN/img1/000301.jpg")
        self.assertIsNotNone(image)
        h, w = image.shape[:2]

        ref_enc = Encoder("cuda:0")
        fast_enc = FastEncoder("cuda:0", precision="fp16", use_cuda_graph=True)

        rng = np.random.default_rng(42)
        for count in (0, 1, 7, 8, 9, 16, 17, 32, 33, 40):
            rows = []
            for _ in range(count):
                x1 = float(rng.integers(0, w - 120))
                y1 = float(rng.integers(0, h - 220))
                rows.append([x1, y1, x1 + 80.0, y1 + 180.0, 0.9, 0.0])
            arr = np.asarray(rows, dtype=np.float32).reshape(-1, 6)
            boxes = Boxes(arr, (h, w))
            ref = ref_enc(image, boxes, 0.25)
            fast = fast_enc(image, boxes, 0.25)
            self.assertEqual(fast.shape, ref.shape)
            if count > 0:
                cos = np.sum(ref * fast, axis=1)
                self.assertGreater(float(np.mean(cos)), 0.999)
                self.assertGreater(float(np.min(cos)), 0.995)

            if count == 40:
                sub = fast_enc(image, boxes, 0.25, indices=[0, 5, 19])
                # Bucket 8 vs bucket 32 selects different FP16 cuDNN kernels (cosine > 0.9999).
                sub_cos = np.sum(sub[[0, 5, 19]] * fast[[0, 5, 19]], axis=1)
                self.assertGreater(float(np.min(sub_cos)), 0.9995)
                mask = np.ones(40, dtype=bool)
                mask[[0, 5, 19]] = False
                np.testing.assert_array_equal(sub[mask], 0.0)

    def test_conditional_tracker_disabled_matches_p3(self):
        raw = Path("runs/b0/test/all/detections/MOT17-02-FRCNN.jsonl")
        embs = Path("runs/b1/test/all/embeddings/MOT17-02-FRCNN.npz")
        rows = [json.loads(line) for line in raw.read_text().splitlines()[:50]]
        with np.load(embs, allow_pickle=False) as z:
            vectors, offsets = z["vectors"], z["offsets"]

        ref = tracker_for("P3")
        cand = fast_tracker_for(conditional=False)
        for i, row in enumerate(rows):
            det = np.asarray(row["xyxy_conf_cls"], dtype=np.float32).reshape(-1, 6)
            feat = vectors[offsets[i]:offsets[i + 1]]
            ref.features = feat
            cand.features = feat
            out_ref = ref.update(Boxes(det, (1, 1)), None)
            out_cand = cand.update(Boxes(det, (1, 1)), None)
            np.testing.assert_array_equal(out_cand, out_ref)

    def test_conditional_live_matches_cached_and_rules(self):
        raw = Path("runs/b0/test/all/detections/MOT17-02-FRCNN.jsonl")
        embs = Path("runs/b1/test/all/embeddings/MOT17-02-FRCNN.npz")
        rows = [json.loads(line) for line in raw.read_text().splitlines()[:50]]
        with np.load(embs, allow_pickle=False) as z:
            vectors, offsets = z["vectors"], z["offsets"]

        cached = fast_tracker_for(clear_iou=0.70, refresh_stride=5, conditional=True)
        current_feat = [None]

        def extract_fn(indices):
            out = np.zeros_like(current_feat[0])
            if indices:
                out[indices] = current_feat[0][indices]
            return out

        live = fast_tracker_for(clear_iou=0.70, refresh_stride=5, conditional=True, extract_fn=extract_fn)
        for i, row in enumerate(rows):
            det = np.asarray(row["xyxy_conf_cls"], dtype=np.float32).reshape(-1, 6)
            feat = vectors[offsets[i]:offsets[i + 1]]
            cached.features = feat
            current_feat[0] = feat
            out_cached = cached.update(Boxes(det, (1, 1)), None)
            out_live = live.update(Boxes(det, (1, 1)), None)
            np.testing.assert_array_equal(out_live, out_cached)

        self.assertGreater(cached.reid_stats["skipped"], 0)
        self.assertEqual(cached.reid_stats, live.reid_stats)

        # Synthetic 7-rule check on select_reid_indices
        cfg = json.loads(Path("results/association/test_inputs.json").read_text())
        t = ConditionalCombinedTracker(cfg, clear_iou=0.70, refresh_stride=5, conditional=True)
        t.frame_id = 10

        class _Obj:
            def __init__(self, tlbr, track_id=None, idx=None):
                self.xyxy = np.asarray(tlbr, dtype=np.float32)
                self.angle = None
                self.track_id = track_id
                self.idx = idx

        # 6 scenarios:
        # 0: valid skip (active, memory present, fresh last_updated=7, risk=0.0, high IoU, unique)
        # 1: lost track -> keep
        # 2: uninitialized memory -> keep
        # 3: overdue refresh (last_updated=5 -> 10-5 >= 5) -> keep
        # 4: risk >= moderate_iou (0.25 >= 0.20) -> keep
        # 5: low IoU (0.50 < 0.70) -> keep
        preds = [
            _Obj([0, 0, 100, 200], track_id=1),
            _Obj([300, 0, 400, 200], track_id=2),
            _Obj([600, 0, 700, 200], track_id=3),
            _Obj([900, 0, 1000, 200], track_id=4),
            _Obj([1200, 0, 1300, 200], track_id=5),
            _Obj([1500, 0, 1600, 200], track_id=6),
        ]
        dets = [
            _Obj([0, 0, 100, 200], idx=0),
            _Obj([300, 0, 400, 200], idx=1),
            _Obj([600, 0, 700, 200], idx=2),
            _Obj([900, 0, 1000, 200], idx=3),
            _Obj([1200, 0, 1300, 200], idx=4),
            _Obj([1500, 0, 1630, 260], idx=5),
        ]
        t.tracked_stracks = [preds[0], preds[2], preds[3], preds[4], preds[5]]  # track 2 is lost
        t.memory = {1: np.ones(512), 2: np.ones(512), 4: np.ones(512), 5: np.ones(512), 6: np.ones(512)}
        t.last_updated = {1: 7, 2: 7, 4: 5, 5: 8, 6: 8}
        t.risk = np.array([0.0, 0.0, 0.0, 0.0, 0.25, 0.0], dtype=np.float32)

        needed, skipped = t.select_reid_indices(preds, dets)
        self.assertEqual(skipped, [0])
        self.assertEqual(needed, [1, 2, 3, 4, 5])
