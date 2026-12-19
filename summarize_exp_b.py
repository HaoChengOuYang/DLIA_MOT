"""Aggregate Experiment B 12-run benchmark and join MOT17/MOT20 TrackEval scores."""
import csv
from pathlib import Path

import numpy as np

MODES = ("global960", "multiscale")
VARIANTS = ("B0", "P3_fastcond")
REPEATS = (1, 2, 3)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def combined_map(path):
    if not path.exists():
        return {}
    return {(r["mode"], r["method"]): r for r in read_csv(path) if r["sequence"] == "COMBINED_SEQ"}


def summarize(perf_dir=Path("results/exp_b/performance"),
              mot17_csv=Path("results/exp_b/MOT17/sequence_metrics.csv"),
              mot20_csv=Path("results/exp_b/MOT20/sequence_metrics.csv")):
    mot17 = combined_map(mot17_csv)
    mot20 = combined_map(mot20_csv)
    output = []
    reference_frames = None

    for mode in MODES:
        mode_det_keys = None
        for variant in VARIANTS:
            repeats = [read_csv(perf_dir / f"{mode}_{variant}_{r}.csv") for r in REPEATS]
            if any(len(run) != 240 for run in repeats):
                raise ValueError(f"Expected 240 rows per repeat for {mode}/{variant}")
            rows = sum(repeats, [])
            frame_keys = [(r["repeat"], r["sequence"], r["frame"]) for r in rows]
            if len(set(frame_keys)) != 720:
                raise ValueError(f"Duplicate frames in {mode}/{variant}")
            if reference_frames is None:
                reference_frames = frame_keys
            elif frame_keys != reference_frames:
                raise ValueError(f"Mismatched frame order for {mode}/{variant}")
            det_keys = [(r["repeat"], r["sequence"], r["frame"], r["detections"]) for r in rows]
            if mode_det_keys is None:
                mode_det_keys = det_keys
            elif det_keys != mode_det_keys:
                raise ValueError(f"Detection count mismatch within {mode}")
            for r in rows:
                stage_sum = (float(r["decode_ms"]) + float(r["yolo_ms"])
                             + float(r["osnet_ms"]) + float(r["tracking_ms"]))
                if abs(stage_sum - float(r["total_ms"])) >= 1e-3:
                    raise ValueError(f"Stage latency sum mismatch in {mode}/{variant}: {r}")

            latency = [float(r["total_ms"]) for r in rows]
            repeat_fps = [1000 / np.mean([float(r["total_ms"]) for r in run]) for run in repeats]
            extracted = sum(int(r["extracted_crops"]) for r in rows)
            skipped = sum(int(r["skipped_crops"]) for r in rows)

            row = {
                "mode": mode,
                "method": variant,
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
                "bench_skip_pct": round(100.0 * skipped / max(1, extracted + skipped), 2) if variant != "B0" else 0.0,
                "peak_allocated_mib": round(max(float(r["peak_allocated_mib"]) for r in rows), 2),
                "peak_reserved_mib": round(max(float(r["peak_reserved_mib"]) for r in rows), 2),
            }
            for prefix, table in (("MOT17", mot17), ("MOT20", mot20)):
                metrics = table.get((mode, variant), {})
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
