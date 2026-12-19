"""Replay B0 detections with frozen OSNet features in first-stage association."""
import argparse
import hashlib
import json
import shutil
import urllib.request

from run_b0 import ROOT, BYTETracker, IterableSimpleNamespace, run_sequence, evaluate
import cv2
import numpy as np
import torch
from ultralytics.engine.results import Boxes
from ultralytics.trackers.utils import matching
from third_party.osnet.osnet import osnet_x1_0

URL = ("https://huggingface.co/kaiyangzhou/osnet/resolve/a5c5cc037c24235cda3b21085b93ad77c9616224/"
       "osnet_x1_0_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth")
SHA = "48df972f72887b95cf3b43b3a07c3a7d2398381aea0f9cae64a7ef11d512b727"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Encoder:
    def __init__(self, device):
        path = ROOT / "runs/osnet/msmt17.pth"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            urllib.request.urlretrieve(URL, path)
        if digest(path) != SHA:
            raise ValueError("OSNet checksum mismatch")
        self.device = device
        self.model = osnet_x1_0(num_classes=4101, pretrained=False)
        self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.model.to(device).eval()
        self.mean = torch.tensor([.485, .456, .406], device=device)[None, :, None, None]
        self.std = torch.tensor([.229, .224, .225], device=device)[None, :, None, None]

    @torch.inference_mode()
    def __call__(self, image, boxes, threshold):
        h, w = image.shape[:2]
        crops, indices = [], []
        features = np.zeros((len(boxes), 512), np.float32)
        for i in np.flatnonzero(boxes.conf >= threshold):
            x, y, r, b = boxes.xyxy[i]
            crop = image[max(0, int(y)):min(h, int(np.ceil(b))), max(0, int(x)):min(w, int(np.ceil(r)))]
            if crop.size:
                crops.append(cv2.resize(crop, (128, 256))[:, :, ::-1])
                indices.append(i)
        if crops:
            inputs = torch.from_numpy(np.stack(crops)).to(self.device).permute(0, 3, 1, 2).float()/255
            vectors = self.model((inputs - self.mean) / self.std)
            features[indices] = torch.nn.functional.normalize(vectors).cpu().numpy()
        return features


def association_cost(base, appearance, weight, policy, threshold):
    if policy == "original":
        return (1-weight)*base + weight*appearance
    if policy == "gated":
        return np.where(base <= threshold, (1-weight)*base + weight*appearance, base)
    if policy == "centered":
        return base + weight*(appearance-.20)
    if policy == "penalty":
        return base + weight*np.maximum(0, appearance-.20)
    raise ValueError(policy)


class ReIDTracker(BYTETracker):
    policy_name = "original"
    audit = None
    def __init__(self, config, weight, alpha):
        super().__init__(IterableSimpleNamespace(**config))
        self.weight, self.alpha = weight, alpha
        self.memory = {}

    def _first_association(self, strack_pool, detections, activated, refind):
        costs = self.first_costs(strack_pool, detections)
        matches, ut, ud = matching.linear_assignment(costs, thresh=self.args.match_thresh)
        if self.audit is not None:
            for i, j in matches:
                self.audit["assigned"] += 1
                self.audit["above_spatial_threshold"] += int(self.base_costs[i, j] > self.args.match_thresh)
        self._apply_matches(matches, strack_pool, detections, activated, refind)
        return ut, ud

    def first_costs(self, strack_pool, detections):
        costs = self.get_dists(strack_pool, detections)
        if self.audit is not None:
            self.base_costs = costs.copy()
        if strack_pool and detections and self.weight:
            spatial = matching.iou_distance(strack_pool, detections)
            feats = self.features[[d.idx for d in detections]]
            for i, track in enumerate(strack_pool):
                old = self.memory.get(track.track_id)
                if old is None:
                    continue
                valid = (spatial[i] <= .9) & np.any(feats, axis=1)
                appearance = (1 - np.clip(feats[valid] @ old, -1, 1)) / 2
                costs[i, valid] = association_cost(costs[i, valid], appearance, self.weight,
                                                   self.policy_name, self.args.match_thresh)
        return costs

    def memory_rate(self, track):
        return self.alpha

    def update(self, boxes, image):
        output = super().update(boxes, image)
        for track in self.tracked_stracks:
            if track.frame_id != self.frame_id or track.score < self.args.track_high_thresh:
                continue
            current = self.features[track.idx]
            if not np.any(current):
                continue
            rate = self.memory_rate(track)
            if rate == 0:
                continue
            old = self.memory.get(track.track_id, current)
            mixed = (1-rate)*old + rate*current
            self.memory[track.track_id] = mixed / max(np.linalg.norm(mixed), 1e-12)
        live = {t.track_id for t in self.tracked_stracks + self.lost_stracks}
        self.memory = {k: v for k, v in self.memory.items() if k in live}
        return output


class Replay:
    embeddings = None

    def __init__(self, encoder, tracker):
        self.encoder, self.tracker = encoder, tracker
        self.embeddings = []

    def read(self, cache, frame, image):
        record = json.loads(cache.readline())
        if record["frame"] != frame:
            raise ValueError(f"Misaligned cache at {frame}")
        boxes = Boxes(np.array(record["xyxy_conf_cls"], np.float32).reshape(-1, 6), image.shape[:2])
        self.tracker.features = self.encoder(image, boxes, self.tracker.args.track_high_thresh)
        if self.embeddings is not None:
            self.embeddings.append(self.tracker.features)
        return boxes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["test", "tune"], default="tune")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--all-tune", action="store_true")
    parser.add_argument("--weight", type=float, default=.25)
    parser.add_argument("--alpha", type=float, default=.1)
    args = parser.parse_args()
    if not (0 <= args.weight <= 1 and 0 < args.alpha <= 1):
        parser.error("weight must be in [0,1] and alpha in (0,1]")
    suffix = "all" if args.split == "test" or args.all_tune else "MOT17-02-FRCNN"
    base = ROOT / "runs/b0" / args.split / suffix
    out = ROOT / "runs/b1" / args.split / suffix
    for folder in ("trackers/B1/data", "videos", "detections", "embeddings"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    lengths = json.loads((base / "lengths.json").read_text())
    config = json.loads((base / "config.json").read_text())
    encoder = Encoder(args.device)
    hashes = {}
    for name, length in lengths.items():
        source = base / "detections" / (name + ".jsonl")
        dest = out / "detections" / source.name
        shutil.copyfile(source, dest)
        hashes[name] = digest(source)
        if hashes[name] != digest(dest):
            raise ValueError(name)
        replay = Replay(encoder, ReIDTracker(config["tracker"], args.weight, args.alpha))
        folder = ROOT / "data/raw/MOT17/train" / name
        actual = run_sequence(folder, out, None, config["tracker"], args, replay)
        gt = f"gt/{name}/gt/gt.txt"
        if length != actual or digest(base / gt) != digest(out / gt):
            raise ValueError(f"GT mismatch: {name}")
        np.savez(out / "embeddings" / (name + ".npz"), vectors=np.concatenate(replay.embeddings),
                 offsets=np.cumsum([0]+[len(f) for f in replay.embeddings]))
    config.update(vars(args), osnet_url=URL, osnet_sha256=SHA, detections_sha256=hashes, min_iou=.1)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    (out / "lengths.json").write_text(json.dumps(lengths, indent=2))
    evaluate(out, lengths, "B1")


if __name__ == "__main__":
    main()
