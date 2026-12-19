"""Render line-crossing counting demos from MOT track files.

Batch mode (default) renders the five locked MOT17 methods plus GT over the
seven test halves with the lines in configs/count_lines.json, and a 2 x 3
comparison grid on the static-camera sequences:

    python demo_counting.py
    python demo_counting.py --methods P3 --sequences MOT17-04-FRCNN

Custom mode counts any MOT file on any image folder with your own lines
(pixel coordinates, A then B; crossing to the left of A->B is IN):

    python demo_counting.py --tracks my.txt --images path/img1 --fps 30 \
        --line 100,500,1800,500 --line 960,50,960,1050 --out my_demo.mp4
    (add --first-image K when track frame 1 is the K-th image)

The overlay shows each box, ID, bottom-centre trajectory, a velocity arrow
with an eight-way direction label (or STOP), every line with its IN side,
the running IN / OUT counts per line and a flash at each counted crossing.
In batch mode GT counts for the same frame are printed for reference. The
output frame rate is playback speed only; it is not inference throughput.
"""
import argparse
import json
import subprocess
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

from counting import Line, LineCounter, MotionAnalyzer, bottom_centre, load_mot
from eval_counting import METHODS, TRACKS, TRAIN, rule_params, test_gt

OUT = Path("results/counting/videos")
W, H = 1280, 720
LINE_COLORS = [(0, 215, 255), (255, 120, 255), (120, 255, 120), (255, 200, 80)]
STATIC = ["MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-09-FRCNN"]


def ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def writer(path, size, fps=30):
    path.parent.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen([ffmpeg(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                             "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                             "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p", "-movflags",
                             "+faststart", str(path)], stdin=subprocess.PIPE)


def color(tid):
    return tuple(int(75 + (tid * k) % 180) for k in (47, 83, 129))


class Overlay:
    """Stateful renderer for one track source on one sequence."""

    def __init__(self, lines, fps, rule, scale, offset, title):
        self.lines, self.scale, self.offset, self.title = lines, scale, offset, title
        self.counters = [LineCounter(l, **rule) for l in lines]
        self.motion = MotionAnalyzer(fps)
        self.trails = defaultdict(lambda: deque(maxlen=int(fps * 2)))
        self.flash = []

    def p(self, x, y):
        return int(round(x * self.scale + self.offset[0])), int(round(y * self.scale + self.offset[1]))

    def step(self, t, boxes):
        points = {tid: (*bottom_centre(*b), b[3]) for tid, b in boxes.items()}
        for k, c in enumerate(self.counters):
            for e in c.update(t, points):
                self.flash.append((t, k, e))
        return self.motion.update(t, boxes)

    def draw(self, im, t, boxes, motion, extra=None):
        for k, line in enumerate(self.lines):
            col = LINE_COLORS[k % len(LINE_COLORS)]
            a, b = self.p(line.ax, line.ay), self.p(line.bx, line.by)
            cv2.line(im, a, b, col, 3, cv2.LINE_AA)
            mx, my = (a[0] + b[0]) // 2, (a[1] + b[1]) // 2
            n = np.array([-(b[1] - a[1]), b[0] - a[0]], float)
            n = n / (np.linalg.norm(n) or 1) * 28
            cv2.arrowedLine(im, (mx, my), (int(mx + n[0]), int(my + n[1])), col, 2, cv2.LINE_AA, tipLength=.35)
            cv2.putText(im, "IN", (int(mx + n[0] * 1.5) - 8, int(my + n[1] * 1.5) + 5), 0, .5, col, 2, cv2.LINE_AA)
        for tid, (x, y, w, h) in boxes.items():
            col = color(tid)
            x1, y1 = self.p(x, y)
            x2, y2 = self.p(x + w, y + h)
            bc = ((x1 + x2) // 2, y2)
            trail = self.trails[tid]
            trail.append(bc)
            if len(trail) > 1:
                cv2.polylines(im, [np.int32(trail)], False, col, 2, cv2.LINE_AA)
            cv2.rectangle(im, (x1, y1), (x2, y2), col, 2)
            cv2.circle(im, bc, 4, col, -1, cv2.LINE_AA)
            mv = motion.get(tid)
            label = str(tid)
            if mv:
                vx, vy, d = mv
                label += " " + d
                if d != "STOP":
                    norm = max(np.hypot(vx, vy), 1e-6)
                    length = min(60, 15 + norm * self.scale * .25)
                    tip = (int(bc[0] + vx / norm * length), int(bc[1] + vy / norm * length))
                    cv2.arrowedLine(im, bc, tip, (255, 255, 255), 3, cv2.LINE_AA, tipLength=.4)
                    cv2.arrowedLine(im, bc, tip, col, 2, cv2.LINE_AA, tipLength=.4)
            ty = max(y1, 16)
            tw = cv2.getTextSize(label, 0, .45, 1)[0][0]
            cv2.rectangle(im, (x1, ty - 16), (x1 + tw + 6, ty), col, -1)
            cv2.putText(im, label, (x1 + 3, ty - 4), 0, .45, (0, 0, 0), 1, cv2.LINE_AA)
        self.flash = [f for f in self.flash if t - f[0] < 12]
        for _, k, e in self.flash:
            cv2.circle(im, self.p(e.x, e.y), 18, LINE_COLORS[k % len(LINE_COLORS)], 3, cv2.LINE_AA)
            cv2.putText(im, e.direction, (self.p(e.x, e.y)[0] + 20, self.p(e.x, e.y)[1] - 10), 0, .6,
                        (255, 255, 255), 2, cv2.LINE_AA)
        self.hud(im, t, len(boxes), extra)

    def hud(self, im, t, n, extra):
        cv2.rectangle(im, (0, 0), (im.shape[1], 36), (34, 25, 18), -1)
        cv2.putText(im, self.title, (12, 25), 0, .7, (179, 240, 112), 2, cv2.LINE_AA)
        cv2.putText(im, extra["info"] if extra else f"Frame {t} | Tracks {n}", (im.shape[1] - 430, 24), 0, .55,
                    (245, 245, 245), 1, cv2.LINE_AA)
        rows = len(self.lines)
        y0 = im.shape[0] - 30 * rows - 12
        panel = im[y0:, :470]
        panel[:] = (panel * .35 + np.array((34, 25, 18)) * .65).astype(np.uint8)
        for k, (line, c) in enumerate(zip(self.lines, self.counters)):
            text = f"{line.name}: IN {c.counts['IN']}  OUT {c.counts['OUT']}"
            if extra and "gt" in extra:
                g = extra["gt"][k].counts
                text += f"   (GT {g['IN']}/{g['OUT']})"
            cv2.putText(im, text, (12, y0 + 24 + 30 * k), 0, .6, LINE_COLORS[k % len(LINE_COLORS)], 2, cv2.LINE_AA)


def letterbox(raw, size):
    h, w = raw.shape[:2]
    s = min(size[0] / w, size[1] / h)
    nw, nh = round(w * s), round(h * s)
    dx, dy = (size[0] - nw) // 2, (size[1] - nh) // 2
    base = np.zeros((size[1], size[0], 3), np.uint8)
    base[dy:dy + nh, dx:dx + nw] = cv2.resize(raw, (nw, nh), interpolation=cv2.INTER_AREA)
    return base, s, (dx, dy)


def repeat(t, fps):
    return round(t * 30 / fps) - round((t - 1) * 30 / fps)


def batch(args):
    config = json.loads(Path("configs/count_lines.json").read_text())
    seqs = args.sequences or list(config["sequences"])
    for m in args.methods:
        out = writer(OUT / f"{m}_counting.mp4", (W, H))
        for name in seqs:
            render_sequence(config, name, [m], out, (W, H))
            print(m, name, flush=True)
        out.stdin.close()
        if out.wait():
            raise RuntimeError("encoding failed")
    if args.grid:
        out = writer(OUT / "grid_static.mp4", (1920, 720))
        for name in [s for s in STATIC if s in seqs]:
            render_sequence(config, name, ["GT", *METHODS], out, (640, 360), grid=True)
            print("grid", name, flush=True)
        out.stdin.close()
        if out.wait():
            raise RuntimeError("encoding failed")


def render_sequence(config, name, sources, out, size, grid=False):
    seq = config["sequences"][name]
    n, fps = seq["seqLength"], seq["frameRate"]
    half = int(n * 0.5)
    lines = [Line(*s["points"], name=s["name"]) for s in seq["lines"].values()]
    rule = rule_params(config["rule"], seq)
    gt = test_gt(name, n)
    data = {s: gt if s == "GT" else load_mot(TRACKS / s / "tracks" / f"{name}.txt") for s in sources}
    gt_counters = [LineCounter(l, **rule) for l in lines]
    overlays = None
    for t in range(1, n - half + 1):
        raw = cv2.imread(str(TRAIN / name / "img1" / f"{t + half:06d}.jpg"))
        base, s, off = letterbox(raw, size)
        if overlays is None:
            overlays = {src: Overlay(lines, fps, rule, s, off, f"{src}  |  {name[:8]}") for src in sources}
        for c in gt_counters:
            c.update(t, {tid: (*bottom_centre(*b), b[3]) for tid, b in gt.get(t, {}).items()})
        panels = []
        for src in sources:
            boxes = data[src].get(t, {})
            motion = overlays[src].step(t, boxes)
            im = base.copy()
            info = f"Frame {t + half} | Tracks {len(boxes)}"
            overlays[src].draw(im, t, boxes, motion, None if grid else {"gt": gt_counters, "info": info})
            panels.append(im)
        frame = np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:6])]) if grid else panels[0]
        for _ in range(repeat(t, fps)):
            out.stdin.write(frame.tobytes())
    verify(name, lines, overlays, gt_counters)


def verify(name, lines, overlays, gt_counters):
    """The rendered counts must equal results/counting/counts.csv exactly."""
    import csv
    with open("results/counting/counts.csv") as f:
        rows = {(r["method"], r["sequence"], r["line"]): r for r in csv.DictReader(f)}
    for k, line in enumerate(lines):
        for src, ov in overlays.items():
            got = ov.counters[k].counts
            r = rows[("B0" if src == "GT" else src, name, line.name)]
            want = (int(r["gt_in"]), int(r["gt_out"])) if src == "GT" else (int(r["pred_in"]), int(r["pred_out"]))
            if (got["IN"], got["OUT"]) != want:
                raise AssertionError(f"{src} {name} {line.name}: video {got} != table {want}")
        g = gt_counters[k].counts
        r = rows[("B0", name, line.name)]
        assert (g["IN"], g["OUT"]) == (int(r["gt_in"]), int(r["gt_out"]))


def custom(args):
    lines = [Line.parse(text, name=f"line{i + 1}") for i, text in enumerate(args.line)]
    tracks = load_mot(args.tracks)
    images = sorted(Path(args.images).glob("*.jpg")) + sorted(Path(args.images).glob("*.png"))
    images = images[args.first_image - 1:]
    first = cv2.imread(str(images[0]))
    rule = dict(margin=args.margin_frac * first.shape[0], confirm=args.confirm, margin_rel=args.margin_rel,
                once=args.once)
    out = writer(Path(args.out), (W, H))
    overlay = None
    for t, path in enumerate(images, 1):
        base, s, off = letterbox(cv2.imread(str(path)), (W, H))
        overlay = overlay or Overlay(lines, args.fps, rule, s, off, Path(args.tracks).stem)
        boxes = tracks.get(t, {})
        overlay.draw(base, t, boxes, overlay.step(t, boxes))
        for _ in range(repeat(t, args.fps)):
            out.stdin.write(base.tobytes())
    out.stdin.close()
    out.wait()
    result = {l.name: dict(c.counts, line=l.as_list()) for l, c in zip(lines, overlay.counters)}
    Path(args.out).with_suffix(".json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="*", default=METHODS + ["GT"])
    ap.add_argument("--sequences", nargs="*")
    ap.add_argument("--no-grid", dest="grid", action="store_false")
    ap.add_argument("--tracks")
    ap.add_argument("--images")
    ap.add_argument("--line", action="append", default=[])
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--first-image", type=int, default=1, help="image index (1-based) for track frame 1")
    ap.add_argument("--margin-frac", type=float, default=0.01)
    ap.add_argument("--margin-rel", type=float, default=0.0)
    ap.add_argument("--confirm", type=int, default=2)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--out", default="results/counting/videos/custom.mp4")
    args = ap.parse_args()
    if args.tracks:
        if not (args.images and args.line):
            ap.error("--tracks needs --images and at least one --line")
        custom(args)
    else:
        batch(args)


if __name__ == "__main__":
    main()
