"""Generate MOT20 train (8,931 frames) cache using PyTorch .pt YOLO11m @ 1280 (max_det=1000)
and FastEncoder OSNet FP16 + CUDA Graph (conf >= 0.25).

Schema matches Exp H: runs/exp_h/mot20_cache_m_1280/{name}.npz containing
boxes (N, 6) float32, vectors (N, 512) float32, offsets (n+1,) int64.
No CMC warps are generated (teammate already has MOT20 warps).
"""
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from detector_modes import sequences
from fast_reid import FastEncoder
from run_b1 import ROOT, Boxes, digest

WEIGHTS = ROOT / "runs/detect/ch_mot17_yolo11m_960/weights/best.pt"
EXPECTED_SHA = "5928ae237650794c48b2f3fcfb279032a22a7ccaaecd34f20f2652d09b9cd993"
OUT_DIR = ROOT / "runs/exp_h/mot20_cache_m_1280"

IMGSZ = 1280
CONF = 0.1
IOU = 0.7
CLASSES = [0]
MAX_DET = 1000
OSNET_CONF = 0.25


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    sha = digest(WEIGHTS)
    if sha != EXPECTED_SHA:
        raise ValueError(f"YOLO11m weights SHA mismatch: {sha} != {EXPECTED_SHA}")
    print(f"[cache_mot20] weights={WEIGHTS} sha256={sha}", flush=True)

    specs = sequences("MOT20")
    total_expected = sum(n for _, n, _, _ in specs)
    assert total_expected == 8931, f"Expected 8931 MOT20 frames, got {total_expected}"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)

    detector = None
    encoder = None
    seq_meta = {}

    for name, n, first, img_dir in specs:
        npz_path = OUT_DIR / f"{name}.npz"
        if npz_path.is_file():
            try:
                with np.load(npz_path, allow_pickle=False) as z:
                    if len(z["offsets"]) - 1 == n and z["boxes"].shape[1] == 6 and z["vectors"].shape[1] == 512:
                        seq_meta[name] = {
                            "frames": n,
                            "dets": int(z["offsets"][-1]),
                            "bytes": int(npz_path.stat().st_size),
                        }
                        print(f"[cache_mot20] skip verified existing {name} ({n} frames)", flush=True)
                        continue
            except Exception:
                pass

        if detector is None:
            detector = YOLO(str(WEIGHTS))
            encoder = FastEncoder("cuda:0", precision="fp16", use_cuda_graph=True)

        print(f"[cache_mot20] start {name} ({n} frames, imgsz={IMGSZ}, max_det={MAX_DET}, PyTorch .pt)", flush=True)
        t0 = perf_counter()
        boxes_list, feats_list = [], []
        for i in range(n):
            img_path = img_dir / f"{first + i:06d}.jpg"
            image = cv2.imread(str(img_path))
            if image is None:
                raise FileNotFoundError(img_path)
            det = detector.predict(
                image,
                imgsz=IMGSZ,
                device=0,
                verbose=False,
                conf=CONF,
                iou=IOU,
                classes=CLASSES,
                max_det=MAX_DET,
            )[0].boxes.cpu().numpy().data.copy()
            det = np.asarray(det, dtype=np.float32).reshape(-1, 6)
            feats = np.asarray(
                encoder(image, Boxes(det, image.shape[:2]), OSNET_CONF),
                dtype=np.float32,
            ).reshape(len(det), 512)
            boxes_list.append(det)
            feats_list.append(feats)
            if (i + 1) % 500 == 0 or (i + 1) == n:
                el = perf_counter() - t0
                print(f"  {name}: {i + 1}/{n} ({(i + 1) / el:.2f} FPS)", flush=True)

        boxes_arr = np.concatenate(boxes_list, axis=0) if boxes_list else np.empty((0, 6), np.float32)
        feats_arr = np.concatenate(feats_list, axis=0) if feats_list else np.empty((0, 512), np.float32)
        offsets_arr = np.cumsum([0] + [len(b) for b in boxes_list], dtype=np.int64)
        assert len(offsets_arr) - 1 == n
        assert len(boxes_arr) == len(feats_arr) == int(offsets_arr[-1])

        tmp = OUT_DIR / f"{name}.tmp.npz"
        np.savez_compressed(tmp, boxes=boxes_arr, vectors=feats_arr, offsets=offsets_arr)
        tmp.replace(npz_path)

        sz = int(npz_path.stat().st_size)
        seq_meta[name] = {"frames": n, "dets": int(offsets_arr[-1]), "bytes": sz}
        print(f"[cache_mot20] saved {name}.npz dets={len(boxes_arr)} size={sz / (1024 ** 2):.2f} MiB", flush=True)

    # Final full verification
    total_frames = 0
    total_dets = 0
    for name, n, _, _ in specs:
        p = OUT_DIR / f"{name}.npz"
        with np.load(p, allow_pickle=False) as z:
            b, v, o = z["boxes"], z["vectors"], z["offsets"]
            assert len(o) - 1 == n
            assert b.shape == (int(o[-1]), 6)
            assert v.shape == (int(o[-1]), 512)
            total_frames += n
            total_dets += int(o[-1])
    assert total_frames == 8931

    meta = {
        "weights_path": "runs/detect/ch_mot17_yolo11m_960/weights/best.pt",
        "weights_sha256": sha,
        "backend": "pytorch_pt",
        "imgsz": IMGSZ,
        "conf": CONF,
        "iou": IOU,
        "classes": CLASSES,
        "max_det": MAX_DET,
        "osnet_conf_thresh": OSNET_CONF,
        "encoder": "FastEncoder(fp16, cuda_graph=True)",
        "total_frames": total_frames,
        "total_dets": total_dets,
        "compressed_npz": True,
        "sequences": seq_meta,
    }
    (OUT_DIR / "ready.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[cache_mot20] DONE total_frames={total_frames} total_dets={total_dets}", flush=True)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
