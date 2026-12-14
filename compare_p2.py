"""Compare B0, B1, P1 and P2 using paired MOT17 sequences."""
import csv
import json
import shutil
import subprocess
from decimal import Decimal
from pathlib import Path

import imageio_ffmpeg

OUT = Path("results/p2")
METHODS = ["B0", "B1", "P1", "P2"]
KEYS = ["HOTA", "IDF1", "MOTA", "IDSW", "CLR_TP", "CLR_FP", "CLR_FN", "Frag"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    root = Path("runs/p2/test/all")
    config = json.loads((root / "config.json").read_text())
    lengths = json.loads((root / "lengths.json").read_text())
    tables = {}
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y"]
    for method in METHODS:
        source = Path("runs") / method.lower() / "test/all"
        cfg = json.loads((source / "config.json").read_text())
        if json.loads((source / "lengths.json").read_text()) != lengths:
            raise ValueError(method)
        for name in lengths:
            for rel in [f"detections/{name}.jsonl", f"gt/{name}/gt/gt.txt"]:
                if (source / rel).read_bytes() != (root / rel).read_bytes():
                    raise ValueError((method, rel))
        if method == "P1" and config["embeddings_sha256"] != cfg["embeddings_sha256"]:
            raise ValueError("Different OSNet inputs")
        with (source / "metrics.csv").open() as stream:
            tables[method] = {r["sequence"]: r for r in csv.DictReader(stream)}
        cmd += ["-threads", "2", "-i", str(source / f"{method}_MOT17.mp4")]
    for filename in ["metrics.csv", "config.json", "lengths.json", "P2_MOT17.mp4"]:
        shutil.copyfile(root / filename, OUT / filename)
    shutil.copytree(root / "evaluation/P2", OUT / "trackeval", dirs_exist_ok=True)
    shutil.copytree(root / "trackers/P2/data", OUT / "tracks", dirs_exist_ok=True)
    with (OUT / "comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sequence", "frames", "metric", *METHODS, "P2_minus_B1", "P2_minus_P1", "P2_minus_B0"])
        for name, row in tables["P2"].items():
            for key in KEYS:
                a, b, p, q = [Decimal(tables[m][name][key]) for m in METHODS]
                writer.writerow([name, row["frames"], key, a, b, p, q, q-b, q-p, q-a])
    filters = "".join(f"[{i}:v]scale=960:540,setsar=1[v{i}];" for i in range(4))
    filters += ("[v0][v1]hstack[top];[v2][v3]hstack[bottom];[top][bottom]vstack[out]")
    subprocess.run(cmd + ["-filter_complex", filters, "-map", "[out]", "-c:v", "libx264",
                          "-threads", "6", "-pix_fmt", "yuv420p", "-crf", "24",
                          "-preset", "veryfast", "-movflags", "+faststart",
                          str(OUT / "B0_B1_P1_P2.mp4")], check=True)


if __name__ == "__main__":
    main()
