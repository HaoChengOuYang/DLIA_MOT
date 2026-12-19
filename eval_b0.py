"""Evaluate split-local MOTChallenge files and export TrackEval's combined row."""
import argparse
import csv
import json
from pathlib import Path

import trackeval


def evaluate(root, lengths, method="B0", benchmark="MOT17"):
    dataset = trackeval.datasets.MotChallenge2DBox({
        "GT_FOLDER": str(root / "gt"),
        "TRACKERS_FOLDER": str(root / "trackers"),
        "TRACKERS_TO_EVAL": [method],
        "SKIP_SPLIT_FOL": True,
        "BENCHMARK": benchmark,
        "SEQ_INFO": lengths,
        "DO_PREPROC": True,
        "PRINT_CONFIG": False,
        "OUTPUT_FOLDER": str(root / "evaluation"),
    })
    evaluator = trackeval.Evaluator({
        "PRINT_CONFIG": False, "PLOT_CURVES": False, "PRINT_RESULTS": False,
        "TIME_PROGRESS": False, "BREAK_ON_ERROR": True,
        "LOG_ON_ERROR": str(root / "errors.log"),
    })
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR({"PRINT_CONFIG": False}),
               trackeval.metrics.Identity({"PRINT_CONFIG": False})]
    results, _ = evaluator.evaluate([dataset], metrics)
    data = results[dataset.get_name()][method]
    rows = []
    for seq in [*lengths, "COMBINED_SEQ"]:
        result = data[seq]["pedestrian"]
        clear = result["CLEAR"]
        row = {"sequence": seq, "frames": sum(lengths.values()) if seq == "COMBINED_SEQ" else lengths[seq]}
        for key, val in [("HOTA", result["HOTA"]["HOTA"].mean()),
                         ("IDF1", result["Identity"]["IDF1"]), ("MOTA", clear["MOTA"])]:
            row[key] = round(float(val) * 100, 4)
        for key in ["IDSW", "CLR_TP", "CLR_FP", "CLR_FN", "Frag"]:
            row[key] = int(clear[key])
        rows.append(row)
    with (root / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(rows[-1])
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    evaluate(root, json.loads((root / "lengths.json").read_text()), next(m for m in ("P3", "P2", "P1", "B1", "B0") if (root / "trackers" / m).exists()))
