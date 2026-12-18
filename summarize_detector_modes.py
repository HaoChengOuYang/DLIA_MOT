"""Aggregate the 18 independent detector-mode runs and join TrackEval scores."""
import csv
from pathlib import Path

import numpy as np

MODES = ("global640", "global960", "multiscale")
METHODS = ("B0", "P3")
REPEATS = (1, 2, 3)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def combined_scores(path):
    if not path.exists():
        return {}
    return {
        (row["mode"], row["method"]): row
        for row in read_csv(path)
        if row["sequence"] == "COMBINED_SEQ"
    }


def summarize(perf_dir=Path("results/detector_modes/performance"),
              mot17_csv=Path("results/detector_modes/MOT17/sequence_metrics.csv"),
              mot20_csv=Path("results/detector_modes/MOT20/sequence_metrics.csv")):
    mot17 = combined_scores(mot17_csv)
    mot20 = combined_scores(mot20_csv)
    output = []
    reference_frames = None
    for mode in MODES:
        mode_det_keys = None
        for method in METHODS:
            repeats = [read_csv(perf_dir / f"{mode}_{method}_{r}.csv") for r in REPEATS]
            if any(len(run) != 240 for run in repeats):
                raise ValueError(f"Expected 240 rows per repeat for {mode}/{method}")
            rows = sum(repeats, [])
            frame_keys = [(r["repeat"], r["sequence"], r["frame"]) for r in rows]
            if len(set(frame_keys)) != 720:
                raise ValueError(f"Duplicate frames in {mode}/{method}")
            if reference_frames is None:
                reference_frames = frame_keys
            elif frame_keys != reference_frames:
                raise ValueError(f"Mismatched frame order for {mode}/{method}")
            det_keys = [(r["repeat"], r["sequence"], r["frame"], r["detections"]) for r in rows]
            if mode_det_keys is None:
                mode_det_keys = det_keys
            elif det_keys != mode_det_keys:
                raise ValueError(f"Detection count mismatch within {mode} between B0 and P3")
            for r in rows:
                stage_sum = (float(r["decode_ms"]) + float(r["yolo_ms"])
                             + float(r["osnet_ms"]) + float(r["tracking_ms"]))
                # B0 writes osnet_ms=0 instead of (encoded - detected), leaving a tiny µs gap (max ~0.002 ms).
                tol = 0.05 if method == "B0" else 1e-3
                if abs(stage_sum - float(r["total_ms"])) >= tol:
                    raise ValueError(f"Stage latency sum mismatch in {mode}/{method}: {r}")

            latency = [float(r["total_ms"]) for r in rows]
            repeat_fps = [1000 / np.mean([float(r["total_ms"]) for r in run]) for run in repeats]
            row = {
                "mode": mode,
                "method": method,
                "frames": len(rows),
                "fps": round(1000 / np.mean(latency), 3),
                "fps_min": round(min(repeat_fps), 3),
                "fps_max": round(max(repeat_fps), 3),
                "mean_ms": round(np.mean(latency), 3),
                "median_ms": round(np.median(latency), 3),
                "p95_ms": round(np.percentile(latency, 95), 3),
                "decode_ms": round(np.mean([float(r["decode_ms"]) for r in rows]), 3),
                "yolo_ms": round(np.mean([float(r["yolo_ms"]) for r in rows]), 3),
                "nms_ms": round(np.mean([float(r["nms_ms"]) for r in rows]), 3),
                "osnet_ms": round(np.mean([float(r["osnet_ms"]) for r in rows]), 3),
                "tracking_ms": round(np.mean([float(r["tracking_ms"]) for r in rows]), 3),
                "peak_allocated_mib": round(max(float(r["peak_allocated_mib"]) for r in rows), 2),
                "peak_reserved_mib": round(max(float(r["peak_reserved_mib"]) for r in rows), 2),
            }
            for prefix, table in (("MOT17", mot17), ("MOT20", mot20)):
                metrics = table.get((mode, method), {})
                for k in ("HOTA", "IDF1", "MOTA", "IDSW"):
                    row[f"{prefix}_{k}"] = metrics.get(k, "")
            output.append(row)

    out_path = perf_dir / "summary.csv"
    with out_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=output[0])
        writer.writeheader()
        writer.writerows(output)
    return output


if __name__ == "__main__":
    summarize()
