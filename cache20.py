"""Single frozen detector and ReID pass on all labeled MOT20 sequences."""
import argparse
import json
from pathlib import Path
import time

from run_b0 import YOLO, cv2, np
from run_b1 import Encoder, SHA, digest

LENGTHS = {"MOT20-02":2782, "MOT20-01":429, "MOT20-03":2405, "MOT20-05":3315}
CACHE = Path("runs/mot20/cache")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("data/raw/MOT20/train"))
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(Path("results/association/test_inputs.json").read_text())
    weights = Path("runs/detect/mot17_yolo11s/weights/best.pt")
    assert digest(weights) == cfg["weights_sha256"] and SHA == cfg["osnet_sha256"]
    detector, encoder = YOLO(str(weights)), Encoder("cuda:0")
    cv2.setNumThreads(2)
    pending = dict(LENGTHS)
    while pending:
        for name,n in list(pending.items()):
            source = args.source/name/"img1"
            if len(list(source.glob("*.jpg"))) != n:
                continue
            print("Starting",name,flush=True)
            for start in range(1,n+1,100):
                path = CACHE/f"{name}_{start:06}.npz"
                if path.exists():
                    continue
                boxes, vectors = [], []
                for frame in range(start,min(start+100,n+1)):
                    image = cv2.imread(str(source/f"{frame:06}.jpg"))
                    if image is None:
                        raise ValueError((name,frame))
                    pred = detector.predict(image, device=0, verbose=False,
                        **{k:cfg[k] for k in ("imgsz","conf","iou","classes","max_det")})[0]
                    det = pred.boxes.cpu().numpy()
                    boxes.append(det.data)
                    vectors.append(encoder(image, det, cfg["tracker"]["track_high_thresh"]))
                temp = path.with_suffix(".tmp.npz")
                np.savez(temp, boxes=np.concatenate(boxes), vectors=np.concatenate(vectors),
                         offsets=np.cumsum([0]+[len(d) for d in boxes]))
                temp.replace(path)
                print(name,frame,sum(map(len,boxes)),flush=True)
            del pending[name]
        if pending and not args.wait:
            raise FileNotFoundError(pending)
        time.sleep(2)


if __name__ == "__main__":
    main()
