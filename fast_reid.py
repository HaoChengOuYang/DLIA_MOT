"""Fast OSNet ReID encoder (FP16 + fixed-bucket CUDA Graph) and conditional extraction."""
import copy
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.trackers.utils import matching

from run_b1 import ROOT, ReIDTracker, SHA, digest
from run_p3 import CombinedTracker
from third_party.osnet.osnet import osnet_x1_0


class FastEncoder:
    """Drop-in replacement for run_b1.Encoder with FP16 + fixed-bucket CUDA Graph replay."""

    def __init__(self, device="cuda:0", precision="fp16", use_cuda_graph=True, buckets=(8, 16, 32)):
        path = ROOT / "runs/osnet/msmt17.pth"
        if digest(path) != SHA:
            raise ValueError("OSNet checksum mismatch")
        self.device = torch.device(device)
        self.precision = precision
        self.dtype = torch.float16 if precision == "fp16" else torch.float32
        self.buckets = tuple(sorted(buckets))
        self.max_bucket = self.buckets[-1]

        self.model = osnet_x1_0(num_classes=4101, pretrained=False)
        self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.model.to(device=self.device, dtype=self.dtype).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=self.dtype)[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=self.dtype)[None, :, None, None]

        self.use_cuda_graph = bool(use_cuda_graph and self.device.type == "cuda")
        self.graphs = {}
        if self.use_cuda_graph:
            self._capture_graphs()

    def _preprocess(self, bgr_uint8):
        x = bgr_uint8.flip(-1).permute(0, 3, 1, 2).to(self.dtype).div_(255.0)
        return (x - self.mean) / self.std

    def _capture_graphs(self):
        pool = None
        for b in self.buckets:
            static_in = torch.zeros((b, 256, 128, 3), device=self.device, dtype=torch.uint8)
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(device=self.device))
            with torch.cuda.stream(stream), torch.inference_mode():
                for _ in range(3):
                    _ = torch.nn.functional.normalize(self.model(self._preprocess(static_in)).float())
            torch.cuda.current_stream(device=self.device).wait_stream(stream)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool), torch.inference_mode():
                static_out = torch.nn.functional.normalize(self.model(self._preprocess(static_in)).float())
            if pool is None:
                pool = graph.pool()
            self.graphs[b] = (graph, static_in, static_out)
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def __call__(self, image, boxes, threshold, indices=None):
        features = np.zeros((len(boxes), 512), np.float32)
        if not len(boxes):
            return features
        selected = (np.flatnonzero(boxes.conf >= threshold) if indices is None
                    else np.asarray(indices, dtype=np.int64))
        if not len(selected):
            return features

        h, w = image.shape[:2]
        crops, valid = [], []
        for i in selected:
            x, y, r, b = boxes.xyxy[i]
            crop = image[max(0, int(y)):min(h, int(np.ceil(b))), max(0, int(x)):min(w, int(np.ceil(r)))]
            if crop.size:
                crops.append(cv2.resize(crop, (128, 256)))
                valid.append(i)
        if not valid:
            return features

        arr = np.ascontiguousarray(np.stack(crops))
        out_chunks = []
        for start in range(0, len(arr), self.max_bucket):
            chunk = arr[start:start + self.max_bucket]
            k = len(chunk)
            if self.use_cuda_graph:
                bucket = next(b for b in self.buckets if b >= k)
                graph, static_in, static_out = self.graphs[bucket]
                static_in[:k].copy_(torch.from_numpy(chunk), non_blocking=False)
                graph.replay()
                out_chunks.append(static_out[:k].cpu().numpy())
            else:
                inp = torch.from_numpy(chunk).to(self.device)
                vec = torch.nn.functional.normalize(self.model(self._preprocess(inp)).float())
                out_chunks.append(vec.cpu().numpy())
        features[valid] = np.concatenate(out_chunks, axis=0)
        return features


class ConditionalCombinedTracker(CombinedTracker):
    """Locked P3 tracker that skips OSNet crops on clear, uncrowded, recently refreshed tracks."""

    def __init__(self, cfg, clear_iou=0.70, refresh_stride=5, conditional=True, extract_fn=None):
        super().__init__(cfg, motion=True, protection=True)
        self.clear_iou = clear_iou
        self.refresh_stride = refresh_stride
        self.conditional = conditional
        self.extract_fn = extract_fn
        self.last_updated = {}
        self.reid_stats = Counter()

    def select_reid_indices(self, predicted, detections):
        det_indices = [d.idx for d in detections]
        if not self.conditional or not predicted or not detections:
            return det_indices, []

        spatial = matching.iou_distance(predicted, detections)
        active_ids = {t.track_id for t in self.tracked_stracks}
        track_near_count = (spatial <= 0.9).sum(axis=1)
        det_near_count = (spatial <= 0.9).sum(axis=0)
        max_cost = 1.0 - self.clear_iou

        needed, skipped = [], []
        for j, det in enumerate(detections):
            idx = det.idx
            skip = False
            if det_near_count[j] == 1:
                i = int(np.argmin(spatial[:, j]))
                if spatial[i, j] <= max_cost and track_near_count[i] == 1:
                    tid = predicted[i].track_id
                    if (tid in active_ids and tid in self.memory
                            and (self.frame_id - self.last_updated.get(tid, -10**9)) < self.refresh_stride
                            and self.risk[idx] < self.policy["moderate_iou"]):
                        skip = True
            if skip:
                skipped.append(idx)
            else:
                needed.append(idx)
        return needed, skipped

    def first_costs(self, strack_pool, detections):
        self.states = {}
        predicted = []
        for track in strack_pool:
            tid = track.track_id
            hist = self.history.get(tid)
            if hist and hist.frame == self.frame_id - 1:
                self.counts[hist.state] += 1
                if hist.state != "warmup":
                    self.states[tid] = hist.state
                if self.enabled and hist.state not in ("warmup", "move"):
                    track = copy.copy(track)
                    track.mean = track.mean.copy()
                    track.mean[:2] += hist.offset(self.frame_id, track.mean[4:6])
            predicted.append(track)

        needed, skipped = self.select_reid_indices(predicted, detections)
        self.reid_stats["frames"] += 1
        self.reid_stats["eligible"] += len(needed) + len(skipped)
        self.reid_stats["extracted"] += len(needed)
        self.reid_stats["skipped"] += len(skipped)
        self.reid_stats["frames_zero"] += int(len(needed) == 0)

        if self.extract_fn is not None:
            self.features = self.extract_fn(needed)
        elif skipped:
            self.features = self.features.copy()
            self.features[skipped] = 0.0

        return ReIDTracker.first_costs(self, predicted, detections)

    def update(self, boxes, image):
        prev_mem = dict(self.memory)
        output = super().update(boxes, image)
        for tid, vec in self.memory.items():
            if vec is not prev_mem.get(tid):
                self.last_updated[tid] = self.frame_id
        self.last_updated = {k: v for k, v in self.last_updated.items() if k in self.memory}
        return output


def fast_tracker_for(clear_iou=0.70, refresh_stride=5, conditional=True, extract_fn=None):
    cfg = json.loads((ROOT / "results/association/test_inputs.json").read_text())
    lock = json.loads((ROOT / "results/association/locked.json").read_text())
    cfg["weight"] = lock["weight"]
    tracker = ConditionalCombinedTracker(
        cfg, clear_iou=clear_iou, refresh_stride=refresh_stride,
        conditional=conditional, extract_fn=extract_fn,
    )
    tracker.policy_name = lock["policy"]
    return tracker
