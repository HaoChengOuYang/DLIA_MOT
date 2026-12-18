"""Camera-motion compensation: sparse-flow affine estimation, per-sequence cache and XYAH Kalman warp.

  python cmc.py --dataset MOT17 --split tune --out runs/v2/cmc/MOT17/tune
  python cmc.py --dataset MOT17 --split test --out runs/v2/cmc/MOT17/test
  python cmc.py --dataset MOT20 --split all  --out runs/v2/cmc/MOT20/all
H[i] maps frame i-1 to frame i (full resolution); H[0] is identity because the tracker starts there.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

MIN_INLIERS = 20
SCALE = .5
IDENTITY = np.array([[1., 0, 0], [0, 1, 0]])
FEATURES = dict(maxCorners=1000, qualityLevel=.01, minDistance=1, blockSize=3, useHarrisDetector=False, k=.04)


def estimate(prev_gray, gray):
    """2x3 similarity transform prev -> current at full resolution, and its RANSAC inlier count."""
    small = [cv2.resize(g, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA) for g in (prev_gray, gray)]
    points = cv2.goodFeaturesToTrack(small[0], mask=None, **FEATURES)
    if points is None or len(points) < MIN_INLIERS:
        return IDENTITY.copy(), 0
    moved, status, _ = cv2.calcOpticalFlowPyrLK(small[0], small[1], points, None)
    ok = status.ravel() == 1
    if ok.sum() < MIN_INLIERS:
        return IDENTITY.copy(), int(ok.sum())
    H, mask = cv2.estimateAffinePartial2D(points[ok], moved[ok], method=cv2.RANSAC)
    inliers = 0 if mask is None else int(mask.sum())
    if H is None or inliers < MIN_INLIERS or not np.isfinite(H).all():
        return IDENTITY.copy(), inliers
    H = H.astype(float)
    H[:, 2] /= SCALE
    return H, inliers


def warp_xyah(mean, cov, H):
    """Warp a ByteTrack XYAH Kalman state: centre/velocity by A (+t on centre), height by scale, aspect kept."""
    A, t = H[:, :2], H[:, 2]
    s = float(np.linalg.norm(A[:, 0]))
    J = np.zeros((8, 8))
    J[0:2, 0:2] = J[4:6, 4:6] = A
    J[2, 2] = J[6, 6] = 1.
    J[3, 3] = J[7, 7] = s
    mean = J @ mean
    mean[:2] += t
    return mean, J @ cov @ J.T


def cache_cmc(images_dir, first, n, out):
    """Write out (.npz) with H (n,2,3) and inliers (n,) for source frames first..first+n-1."""
    H, inliers = [IDENTITY.copy()], [MIN_INLIERS]
    prev = None
    for frame in range(first, first + n):
        path = Path(images_dir) / f"{frame:06d}.jpg"
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(path)
        if prev is not None:
            h, k = estimate(prev, gray)
            H.append(h)
            inliers.append(k)
        prev = gray
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, H=np.stack(H), inliers=np.array(inliers))
    return np.stack(H), np.array(inliers)


def sequences(dataset, split):
    from cache_v2 import MOT17, MOT20
    if dataset == "MOT20":
        from cache20 import LENGTHS
        return [(name, MOT20 / name / "img1", 1, n) for name, n in LENGTHS.items()]
    from prepare_mot17 import SEQUENCES, parse_seqinfo
    from run_b0 import bounds
    out = []
    for name in SEQUENCES:
        first, last = bounds(parse_seqinfo(MOT17 / name)[0], split)
        out.append((name, MOT17 / name / "img1", first, last - first + 1))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["MOT17", "MOT20"], required=True)
    parser.add_argument("--split", choices=["tune", "test", "all"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for name, images, first, n in sequences(args.dataset, args.split):
        H, inliers = cache_cmc(images, first, n, args.out / f"{name}.npz")
        t = np.hypot(H[1:, 0, 2], H[1:, 1, 2])
        s = np.linalg.norm(H[1:, :, 0], axis=1)
        print(f"{name} frames={n} median|t|={np.median(t):.3f}px median|s-1|={np.median(abs(s - 1)):.5f} "
              f"fallbacks={(inliers[1:] < MIN_INLIERS).sum()}", flush=True)


if __name__ == "__main__":
    main()
