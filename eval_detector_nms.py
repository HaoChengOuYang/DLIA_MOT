"""Locate where YOLO candidates stop covering MOT17 tune pedestrians."""
import json
from collections import Counter

import numpy as np
from ultralytics.utils.ops import scale_boxes, xywh2xyxy

from eval_tiles import FULL, WEIGHTS, WEIGHT_SHA, cv2, load_gt, predict, split_inputs, torch
from optimize import write
from run_b0 import YOLO
from run_b1 import ROOT, digest


OUT = ROOT / "results/detector_nms"
CACHE = ROOT / "runs/detector_nms"
OPTIONS = dict(conf=.1, iou=.7, classes=[0], max_det=300)


def coverage(gt, boxes):
    """Independent GT coverage is monotonic as candidate sets shrink."""
    if not len(gt) or not len(boxes):
        return np.zeros(len(gt), dtype=bool)
    left = np.maximum(gt[:, None, :2], boxes[None, :, :2])
    right = np.minimum(gt[:, None, 2:4], boxes[None, :, 2:4])
    intersection = np.maximum(right - left, 0).prod(axis=2)
    ga = (gt[:, 2:4] - gt[:, :2]).prod(axis=1)[:, None]
    ba = np.maximum(boxes[:, 2:4] - boxes[:, :2], 0).prod(axis=1)
    return np.any(intersection >= .5 * (ga + ba - intersection), axis=1)


def main():
    if digest(WEIGHTS) != WEIGHT_SHA:
        raise ValueError("Wrong YOLO11m checkpoint")
    torch.set_num_threads(1)
    cv2.setNumThreads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    _, source, specs = split_inputs("tune")
    assert sum(n for _, n, _, _ in specs) == 532
    model = YOLO(str(WEIGHTS))
    current = {}
    totals = Counter()
    rows = []
    for name, n, first, images in specs:
        grouped = load_gt(source / "gt" / name / "gt/gt.txt")
        pre, post = [], []
        counts = Counter()
        for i in range(n):
            path = images / f"{first+i:06d}.jpg"
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(path)
            if model.predictor is None:
                predict(model, image, FULL, OPTIONS)
                original = model.predictor.postprocess

                def intercept(preds, tensor, originals, **kwargs):
                    raw = preds[0] if isinstance(preds, (list, tuple)) else preds
                    if raw.ndim != 3 or raw.shape[0:2] != (1, 5):
                        raise ValueError(f"Expected one-class YOLO head: {raw.shape}")
                    frame = raw[0].T.clone()
                    frame[:, :4] = xywh2xyxy(frame[:, :4])
                    # NMS promotes the decoded boxes when it appends float class IDs.
                    frame = frame.float()
                    frame[:, :4] = scale_boxes(tensor.shape[2:], frame[:, :4], image.shape)
                    current["raw"] = frame.float().cpu().numpy()
                    return original(preds, tensor, originals, **kwargs)

                model.predictor.postprocess = intercept
            final = predict(model, image, FULL, OPTIONS).astype(np.float32)
            if len(final) >= OPTIONS["max_det"]:
                raise AssertionError(f"Detection cap can confound NMS losses: {path}")
            raw = current.pop("raw")
            scored = raw[raw[:, 4] > OPTIONS["conf"]]
            pre.append(scored)
            post.append(final)
            annotations = np.asarray(grouped[i + 1]).reshape(-1, 9)
            boxes = annotations[:, 2:6].copy()
            boxes[:, 2:4] += boxes[:, :2]
            a, b, c = (coverage(boxes, det) for det in (raw, scored, final))
            if np.any(b & ~a) or np.any(c & ~b):
                raise AssertionError(f"Non-monotonic coverage: {path}")
            crowded = np.zeros(len(boxes), dtype=bool)
            for j, box in enumerate(boxes):
                overlap = np.maximum(np.minimum(box[2:4], boxes[:, 2:4]) -
                                     np.maximum(box[:2], boxes[:, :2]), 0).prod(axis=1)
                overlap[j] = 0
                crowded[j] = np.any(overlap >= .2 * np.prod(box[2:4] - box[:2]))
            for key, mask in (("all", np.ones(len(boxes), dtype=bool)), ("overlap", crowded),
                              ("visibility_lt25", annotations[:, 8] < .25)):
                for metric, values in (("gt", mask), ("no_candidate", mask & ~a),
                                       ("score_loss", mask & a & ~b), ("nms_loss", mask & b & ~c),
                                       ("covered", mask & c)):
                    counts[key, metric] += int(values.sum())
        np.savez_compressed(CACHE / f"{name}.npz", pre=np.concatenate(pre), post=np.concatenate(post),
                            pre_offsets=np.cumsum([0, *map(len, pre)]), post_offsets=np.cumsum([0, *map(len, post)]))
        totals.update(counts)
        rows.extend(coverage_rows(name, counts))
        print(name, coverage_rows(name, counts)[0], flush=True)
    rows.extend(coverage_rows("COMBINED_SEQ", totals))
    write(OUT / "diagnosis.csv", rows)
    (OUT / "protocol.json").write_text(json.dumps(dict(weights_sha256=WEIGHT_SHA, imgsz=1280,
        frames=532, split="MOT17 tune", coverage_iou=.5, overlap_fraction=.2, **OPTIONS), indent=2) + "\n")
    print(rows[-3:], flush=True)


def coverage_rows(name, counts):
    return [dict(sequence=name, subset=key, **{m: counts[key, m] for m in
                ("gt", "no_candidate", "score_loss", "nms_loss", "covered")})
            for key in ("all", "overlap", "visibility_lt25")]


if __name__ == "__main__":
    main()
