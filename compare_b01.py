"""Validate paired inputs, export B1 minus B0 metrics and a synchronized video."""
import csv
import hashlib
import json
import shutil
import subprocess
from decimal import Decimal
from pathlib import Path

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/b0_b1"


def compare():
    a, b = [ROOT / "runs" / method / "test/all" for method in ("b0", "b1")]
    lengths = json.loads((a / "lengths.json").read_text())
    config = json.loads((b / "config.json").read_text())
    if lengths != json.loads((b / "lengths.json").read_text()):
        raise ValueError("Different frame counts")
    for seq in lengths:
        for relative in (f"gt/{seq}/gt/gt.txt", f"detections/{seq}.jsonl"):
            if (a / relative).read_bytes() != (b / relative).read_bytes():
                raise ValueError(relative)
        sha = hashlib.sha256((a / "detections" / f"{seq}.jsonl").read_bytes()).hexdigest()
        if config["detections_sha256"][seq] != sha:
            raise ValueError(seq)
    tables = []
    for method, root in (("B0", a), ("B1", b)):
        dest = OUT / method
        dest.mkdir(parents=True, exist_ok=True)
        for file in ("config.json", "lengths.json", "metrics.csv", f"{method}_MOT17.mp4"):
            shutil.copyfile(root / file, dest / file)
        for folder, target in [(f"evaluation/{method}", "trackeval"), (f"trackers/{method}/data", "tracks")]:
            shutil.copytree(root / folder, dest / target, dirs_exist_ok=True)
        with (root / "metrics.csv").open() as stream:
            tables.append({row["sequence"]: row for row in csv.DictReader(stream)})
    with (OUT / "comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sequence", "frames", "metric", "B0", "B1", "B1_minus_B0"])
        for name in [*lengths, "COMBINED_SEQ"]:
            x, y = [table[name] for table in tables]
            if x["frames"] != y["frames"]:
                raise ValueError(name)
            for key in ("HOTA", "IDF1", "MOTA", "IDSW", "CLR_TP", "CLR_FP", "CLR_FN", "Frag"):
                diff = Decimal(y[key]) - Decimal(x[key])
                writer.writerow([name, x["frames"], key, x[key], y[key], diff])
                if name == "COMBINED_SEQ":
                    print(key, x[key], y[key], diff)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y",
                    "-i", str(a / "B0_MOT17.mp4"), "-i", str(b / "B1_MOT17.mp4"),
                    "-filter_complex", "[0:v]scale=960:540[l];[1:v]scale=960:540[r];[l][r]hstack",
                    "-c:v", "libx264", "-threads", "6", "-preset", "veryfast", "-crf", "22",
                    "-movflags", "+faststart", str(OUT / "B0_vs_B1.mp4")], check=True)


if __name__ == "__main__":
    compare()
