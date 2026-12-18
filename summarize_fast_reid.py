"""Aggregate the 18 Experiment A benchmark runs and compare against PR #2 P3 baseline."""
import csv
from pathlib import Path

import numpy as np

MODES = ("global640", "global960", "multiscale")
VARIANTS = ("P3_fp16graph", "P3_fastcond")
REPEATS = (1, 2, 3)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def combined_map(path):
    if not path.exists():
        return {}
    return {
        (row["mode"], row["method"]): row
        for row in read_csv(path)
        if row["sequence"] == "COMBINED_SEQ"
    }


def summarize(perf_dir=Path("results/fast_reid/performance"),
              base_summary=Path("results/detector_modes/performance/summary.csv"),
              mot17_csv=Path("results/fast_reid/mot17_metrics.csv"),
              mot20_csv=Path("results/fast_reid/mot20_metrics.csv")):
    base_rows = {(r["mode"], r["method"]): r for r in read_csv(base_summary)} if base_summary.exists() else {}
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
                raise ValueError(f"Detection count mismatch within {mode} between variants")
            for r in rows:
                stage_sum = (float(r["decode_ms"]) + float(r["yolo_ms"])
                             + float(r["osnet_ms"]) + float(r["tracking_ms"]))
                if abs(stage_sum - float(r["total_ms"])) >= 1e-3:
                    raise ValueError(f"Stage latency sum mismatch in {mode}/{variant}: {r}")

            latency = [float(r["total_ms"]) for r in rows]
            repeat_fps = [1000 / np.mean([float(r["total_ms"]) for r in run]) for run in repeats]
            extracted = sum(int(r["extracted_crops"]) for r in rows)
            skipped = sum(int(r["skipped_crops"]) for r in rows)
            fps = round(1000 / np.mean(latency), 3)
            p95_ms = round(np.percentile(latency, 95), 3)

            base_p3 = base_rows.get((mode, "P3"), {})
            base_fps = float(base_p3["fps"]) if base_p3 else None
            base_p95 = float(base_p3["p95_ms"]) if base_p3 else None

            row = {
                "mode": mode,
                "method": variant,
                "frames": len(rows),
                "fps": fps,
                "fps_min": round(min(repeat_fps), 3),
                "fps_max": round(max(repeat_fps), 3),
                "speedup_vs_p3": round(fps / base_fps, 2) if base_fps else "",
                "mean_ms": round(np.mean(latency), 3),
                "median_ms": round(np.median(latency), 3),
                "p95_ms": p95_ms,
                "p95_reduction_x": round(base_p95 / p95_ms, 1) if base_p95 else "",
                "decode_ms": round(np.mean([float(r["decode_ms"]) for r in rows]), 3),
                "yolo_ms": round(np.mean([float(r["yolo_ms"]) for r in rows]), 3),
                "nms_ms": round(np.mean([float(r["nms_ms"]) for r in rows]), 3),
                "osnet_ms": round(np.mean([float(r["osnet_ms"]) for r in rows]), 3),
                "tracking_ms": round(np.mean([float(r["tracking_ms"]) for r in rows]), 3),
                "bench_skip_pct": round(100.0 * skipped / max(1, extracted + skipped), 2),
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
