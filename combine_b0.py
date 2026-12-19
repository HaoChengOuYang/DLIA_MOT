"""Join full sequences at 720p/30 fps for playback only."""
import argparse
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg


def combine(root):
    method = next(m for m in ("P3", "P2", "P1", "B1", "B0") if (root / "trackers" / m).exists())
    names = list(json.loads((root / "lengths.json").read_text()))
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y"]
    filters = []
    for i, name in enumerate(names):
        cmd.extend(["-threads", "2", "-i", str(root / "videos" / (name + ".mp4"))])
        filters.append(f"[{i}:v]scale=1280:720:force_original_aspect_ratio=decrease,"
                       f"pad=1280:720:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=30[v{i}]")
    filters.append("".join(f"[v{i}]" for i in range(len(names))) +
                   f"concat=n={len(names)}:v=1:a=0[out]")
    subprocess.run(cmd + ["-filter_complex", ";".join(filters), "-map", "[out]", "-c:v", "libx264",
                          "-threads", "6", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
                          "-movflags", "+faststart", str(root / f"{method}_MOT17.mp4")], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    combine(parser.parse_args().root)
