"""Choose two virtual counting lines per sequence using train-split GT only.

Candidates are horizontal and vertical lines at 5 % steps between 20 % and
90 % of the image, inset by 2 % at each end. Each candidate is scored by the
number of GT crossings in the first 40 % of the sequence (the train split)
with the fixed counting rule. The best horizontal and the best vertical
candidate (ties go to the lower percentage) are written to
configs/count_lines.json. Neither the tune nor the test split is read, so
the line is fixed before any tracker output is counted.

Pass --manual SEQ=x1,y1,x2,y2 to override any sequence with a custom line.
"""
import argparse
import configparser
import json
from pathlib import Path

from counting import Line, count_frames, load_mot

TRAIN = Path("data/raw/MOT17/train")
SEQUENCES = ["MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-05-FRCNN", "MOT17-09-FRCNN",
             "MOT17-10-FRCNN", "MOT17-11-FRCNN", "MOT17-13-FRCNN"]
STATIC = {"MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-09-FRCNN"}
RULE = {"margin_frac": 0.01, "confirm": 2, "extent_tol": 0.0}


def seqinfo(folder):
    info = configparser.ConfigParser()
    info.read(folder / "seqinfo.ini")
    s = info["Sequence"]
    return {k: s.getint(k) for k in ("seqLength", "imWidth", "imHeight", "frameRate")}


def candidates(w, h):
    for k in range(20, 91, 5):
        y, x = h * k / 100, w * k / 100
        yield Line(0.02 * w, y, 0.98 * w, y, name=f"horizontal_{k}")
        yield Line(x, 0.98 * h, x, 0.02 * h, name=f"vertical_{k}")


def params(info):
    return dict(margin=RULE["margin_frac"] * info["imHeight"], confirm=RULE["confirm"], extent_tol=RULE["extent_tol"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manual", nargs="*", default=[], help="SEQ=x1,y1,x2,y2")
    ap.add_argument("--out", default="configs/count_lines.json")
    args = ap.parse_args()
    manual = dict(item.split("=", 1) for item in args.manual)
    config = {"rule": RULE, "selection": "train split GT (frames 1..floor(0.4 N))", "sequences": {}}
    for name in SEQUENCES:
        info = seqinfo(TRAIN / name)
        end = int(info["seqLength"] * 0.4)
        gt = {t: v for t, v in load_mot(TRAIN / name / "gt/gt.txt", gt=True).items() if t <= end}
        lines = {}
        if name in manual:
            lines["manual"] = (Line.parse(manual[name], "manual"), None, [])
        else:
            scored = []
            for cand in candidates(info["imWidth"], info["imHeight"]):
                c = count_frames(gt, cand, end, **params(info))
                scored.append((c.counts["IN"] + c.counts["OUT"], cand.name, cand, c.counts))
            for kind in ("horizontal", "vertical"):
                best = sorted((s for s in scored if s[1].startswith(kind)), key=lambda s: (-s[0], int(s[1].split("_")[1])))
                lines[kind] = (best[0][2], best[0][3], [(s[1], s[0]) for s in best[:3]])
        config["sequences"][name] = {
            "camera": "static" if name in STATIC else "moving", "train_frames": end, **info,
            "lines": {k: {"name": l.name, "points": [round(v, 1) for v in l.as_list()],
                          "train_crossings": c, "top3": top} for k, (l, c, top) in lines.items()}}
        print(name, {k: (v[0].name, v[1]) for k, v in lines.items()})
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
