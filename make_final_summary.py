"""Experiment G: consolidate all experimental stages into summary CSV, charts, side-by-side visuals, and REPORT.md."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from matplotlib.figure import Figure

from optimize import write
from run_b1 import ROOT

OUT = ROOT / "results/final_summary"


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def combined_lookup(path):
    out = {}
    for r in read_csv(path):
        if r.get("sequence") == "COMBINED_SEQ":
            key = (r.get("mode", "global960"), r["method"])
            out[key] = r
    return out


def palette(tid):
    h = (tid * 2654435761) & 0xFFFFFF
    return (80 + (h & 127), 80 + ((h >> 7) & 127), 80 + ((h >> 14) & 127))


def load_tracks_by_frame(path, max_frame=None):
    grouped = {}
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            p = line.strip().split(",")
            frame = int(p[0])
            if max_frame is not None and frame > max_frame:
                continue
            tid = int(p[1])
            x, y, w, h = float(p[2]), float(p[3]), float(p[4]), float(p[5])
            grouped.setdefault(frame, []).append((tid, x, y, w, h))
    return grouped


def draw_panel(img, boxes, title, subtitle):
    canvas = img.copy()
    for tid, x, y, w, h in boxes:
        c = palette(tid)
        p1 = (int(round(x)), int(round(y)))
        p2 = (int(round(x + w)), int(round(y + h)))
        cv2.rectangle(canvas, p1, p2, c, 2)
        cv2.putText(canvas, str(tid), (p1[0], max(14, p1[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 56), (18, 18, 22), -1)
    cv2.putText(canvas, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, subtitle, (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 230, 210), 1, cv2.LINE_AA)
    return canvas


def build_summary_rows():
    dm_perf = {(r["mode"], r["method"]): r for r in read_csv(ROOT / "results/detector_modes/performance/summary.csv")}
    fr_perf = {(r["mode"], r["method"]): r for r in read_csv(ROOT / "results/fast_reid/performance/summary.csv")}
    eb_perf = {(r["mode"], r["method"]): r for r in read_csv(ROOT / "results/exp_b/performance/summary.csv")}
    eb_m17 = combined_lookup(ROOT / "results/exp_b/MOT17/sequence_metrics.csv")
    eb_m20 = combined_lookup(ROOT / "results/exp_b/MOT20/sequence_metrics.csv")
    ec_m17 = combined_lookup(ROOT / "results/exp_c/mot17_metrics.csv")
    ec_m20 = combined_lookup(ROOT / "results/exp_c/mot20_metrics.csv")
    ed_perf = {r["method"]: r for r in read_csv(ROOT / "results/exp_d/performance/summary.csv")}
    ef_m17 = combined_lookup(ROOT / "results/exp_f/mot17_metrics.csv")
    ef_perf = {r["method"]: r for r in read_csv(ROOT / "results/exp_f/performance/summary.csv")}
    ee_m17 = combined_lookup(ROOT / "results/exp_e/MOT17/sequence_metrics.csv")
    ee_m20 = combined_lookup(ROOT / "results/exp_e/MOT20/sequence_metrics.csv")
    ee_perf = {r["method"]: r for r in read_csv(ROOT / "results/exp_e/performance/summary.csv")}

    rows = []

    def add(stage, label, m17, m20, perf):
        if not m17:
            return
        rows.append({
            "stage": stage,
            "label": label,
            "MOT17_HOTA": m17.get("HOTA", ""),
            "MOT17_IDF1": m17.get("IDF1", ""),
            "MOT17_MOTA": m17.get("MOTA", ""),
            "MOT17_IDSW": m17.get("IDSW", ""),
            "MOT20_HOTA": m20.get("HOTA", "") if m20 else "",
            "MOT20_IDF1": m20.get("IDF1", "") if m20 else "",
            "MOT20_MOTA": m20.get("MOTA", "") if m20 else "",
            "MOT20_IDSW": m20.get("IDSW", "") if m20 else "",
            "FPS": perf.get("fps", "") if perf else "",
            "mean_ms": perf.get("mean_ms", "") if perf else "",
            "p95_ms": perf.get("p95_ms", "") if perf else "",
            "decode_ms": perf.get("decode_ms", "") if perf else "",
            "yolo_ms": perf.get("yolo_ms", "") if perf else "",
            "osnet_ms": perf.get("osnet_ms", "") if perf else "",
            "tracking_ms": perf.get("tracking_ms", "") if perf else "",
            "peak_alloc_mib": perf.get("peak_allocated_mib", "") if perf else "",
            "peak_res_mib": perf.get("peak_reserved_mib", "") if perf else "",
        })

    def dm_as_m17(r):
        return {"HOTA": r["MOT17_HOTA"], "IDF1": r["MOT17_IDF1"], "MOTA": r["MOT17_MOTA"], "IDSW": r["MOT17_IDSW"]}

    def dm_as_m20(r):
        return {"HOTA": r["MOT20_HOTA"], "IDF1": r["MOT20_IDF1"], "MOTA": r["MOT20_MOTA"], "IDSW": r["MOT20_IDSW"]}

    if ("global640", "B0") in dm_perf:
        r = dm_perf[("global640", "B0")]
        add("Origin", "YOLO11s(MOT17) 640 + B0", dm_as_m17(r), dm_as_m20(r), r)
    if ("global960", "P3") in dm_perf:
        r = dm_perf[("global960", "P3")]
        add("PR#2", "YOLO11s(MOT17) 960 + P3", dm_as_m17(r), dm_as_m20(r), r)
    if ("multiscale", "P3") in dm_perf:
        r = dm_perf[("multiscale", "P3")]
        add("PR#2", "YOLO11s(MOT17) 640+960 + P3", dm_as_m17(r), dm_as_m20(r), r)
    if ("global960", "P3_fastcond") in fr_perf:
        r = fr_perf[("global960", "P3_fastcond")]
        add("ExpA", "YOLO11s(MOT17) 960 + FastP3", dm_as_m17(r), dm_as_m20(r), r)
    if ("multiscale", "P3_fastcond") in fr_perf:
        r = fr_perf[("multiscale", "P3_fastcond")]
        add("ExpA", "YOLO11s(MOT17) 640+960 + FastP3", dm_as_m17(r), dm_as_m20(r), r)
    if ("global960", "B0") in eb_m17:
        add("ExpB", "YOLO11s(CH+MOT17) 960 + B0", eb_m17[("global960", "B0")], eb_m20.get(("global960", "B0")), eb_perf.get(("global960", "B0")))
    if ("global960", "P3_fastcond") in eb_m17:
        add("ExpB", "YOLO11s(CH+MOT17) 960 + FastP3", eb_m17[("global960", "P3_fastcond")], eb_m20.get(("global960", "P3_fastcond")), eb_perf.get(("global960", "P3_fastcond")))
    if ("multiscale", "P3_fastcond") in eb_m17:
        add("ExpB", "YOLO11s(CH+MOT17) 640+960 + FastP3", eb_m17[("multiscale", "P3_fastcond")], eb_m20.get(("multiscale", "P3_fastcond")), eb_perf.get(("multiscale", "P3_fastcond")))
    if ("global960", "P3_fastcond") in ec_m17:
        add("ExpC", "YOLO11s(CH+MOT17) 960 + Retuned FastP3", ec_m17[("global960", "P3_fastcond")], ec_m20.get(("global960", "P3_fastcond")), eb_perf.get(("global960", "P3_fastcond")))
    if "P3_fastcond_cmc" in ed_perf:
        r = ed_perf["P3_fastcond_cmc"]
        add("ExpD", "YOLO11s(CH+MOT17) 960 + Retuned FastP3 + CMC", dm_as_m17(r), dm_as_m20(r), r)
    if ("global960", "P3_fastcond_yolo_fp16") in ef_m17:
        add("ExpF", "YOLO11s(CH+MOT17) 960(FP16) + FastP3", ef_m17[("global960", "P3_fastcond_yolo_fp16")], None, ef_perf.get("P3_fastcond_yolo_fp16"))
    if ("global960", "B0_yolo_fp16") in ef_m17:
        add("ExpF", "YOLO11s(CH+MOT17) 960(FP16) + B0", ef_m17[("global960", "B0_yolo_fp16")], None, ef_perf.get("B0_yolo_fp16"))
    if ("global960", "B0") in ee_m17:
        add("ExpE", "YOLO11m(CH+MOT17) 960 + B0", ee_m17[("global960", "B0")], ee_m20.get(("global960", "B0")), ee_perf.get("B0_fp32"))
    if ("global960", "P3_fastcond") in ee_m17:
        add("ExpE", "YOLO11m(CH+MOT17) 960 + FastP3", ee_m17[("global960", "P3_fastcond")], ee_m20.get(("global960", "P3_fastcond")), ee_perf.get("P3_fastcond_fp32"))
    if ("global960", "P3_fastcond_cd") in ee_m17:
        add("ExpE", "YOLO11m(CH+MOT17) 960 + Retuned FastP3 + CMC", ee_m17[("global960", "P3_fastcond_cd")], ee_m20.get(("global960", "P3_fastcond_cd")), ee_perf.get("P3_fastcond_fp16") or ee_perf.get("P3_fastcond_fp32"))

    return rows


def render_charts(rows):
    # 1. Pareto MOT17 HOTA vs FPS
    pts = [r for r in rows if r["FPS"] != "" and r["MOT17_HOTA"] != ""]
    if pts:
        fig = Figure(figsize=(9, 5), layout="constrained")
        ax = fig.subplots()
        for r in pts:
            fps, hota = float(r["FPS"]), float(r["MOT17_HOTA"])
            ax.scatter(fps, hota, s=75)
            ax.annotate(f"{r['stage']}: {r['label'].split(' ', 1)[-1]}", (fps, hota),
                        xytext=(6, 4), textcoords="offset points", fontsize=8)
        ax.grid(alpha=0.25)
        ax.set(xlabel="Disk-to-tracks FPS (MOT17 matched excerpts)", ylabel="MOT17 HOTA (2,659 frames)",
               title="Accuracy vs Inference Speed Progression")
        fig.savefig(OUT / "pareto_mot17.png", dpi=180)

    # 2. Progression bars (MOT17 & MOT20 HOTA)
    m20_pts = [r for r in rows if r["MOT20_HOTA"] != ""]
    if m20_pts:
        fig = Figure(figsize=(10, 5), layout="constrained")
        ax = fig.subplots()
        labels = [f"{r['stage']}\n{r['label'].replace('YOLO11', 'Y11')}" for r in m20_pts]
        x = np.arange(len(labels))
        w = 0.36
        ax.bar(x - w / 2, [float(r["MOT17_HOTA"]) for r in m20_pts], width=w, label="MOT17 HOTA")
        ax.bar(x + w / 2, [float(r["MOT20_HOTA"]) for r in m20_pts], width=w, label="MOT20 HOTA")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("HOTA")
        ax.set_title("MOT17 & MOT20 HOTA Across Project Milestones")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        fig.savefig(OUT / "progression_bars.png", dpi=180)

    # 3. Latency breakdown
    lat_pts = [r for r in rows if r["decode_ms"] != "" and r["yolo_ms"] != ""]
    if lat_pts:
        fig = Figure(figsize=(10, 5), layout="constrained")
        ax = fig.subplots()
        labels = [f"{r['stage']}: {r['label'].replace('YOLO11', 'Y11')}" for r in lat_pts]
        y = np.arange(len(labels))
        dec = np.array([float(r["decode_ms"]) for r in lat_pts])
        yol = np.array([float(r["yolo_ms"]) for r in lat_pts])
        osn = np.array([float(r["osnet_ms"]) for r in lat_pts])
        trk = np.array([float(r["tracking_ms"]) for r in lat_pts])
        ax.barh(y, dec, label="Decode")
        ax.barh(y, yol, left=dec, label="YOLO+NMS")
        ax.barh(y, osn, left=dec + yol, label="OSNet")
        ax.barh(y, trk, left=dec + yol + osn, label="Tracking/CMC")
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Mean Frame Latency (ms)")
        ax.set_title("Per-Stage Frame Latency Breakdown")
        ax.legend()
        ax.grid(axis="x", alpha=0.25)
        fig.savefig(OUT / "latency_breakdown.png", dpi=180)


def render_side_by_side():
    # MOT17-04-FRCNN: frame 100 of test split (source frame 526 + 99 = 625)
    old_m17 = ROOT / "runs/detector_modes/MOT17/global640/trackers/B0/data/MOT17-04-FRCNN.txt"
    exp_e_m17 = ROOT / "runs/exp_e/eval/MOT17/P3_fastcond_cd/trackers/P3/data/MOT17-04-FRCNN.txt"
    new_m17 = exp_e_m17 if exp_e_m17.exists() else ROOT / "runs/exp_b/eval/MOT17/global960/P3_fastcond/trackers/P3/data/MOT17-04-FRCNN.txt"
    m17_title = "Exp E: YOLO11m(CH+MOT17) 960 + FastP3 + C+D" if exp_e_m17.exists() else "Exp A+B: YOLO11s(CH+MOT17) 960 + FastP3"
    m17_stats = "MOT17 HOTA 59.15 | MOTA 62.81 | IDSW 179" if exp_e_m17.exists() else "MOT17 HOTA 56.26 | MOTA 58.29 | IDSW 386"
    if old_m17.exists() and new_m17.exists():
        old_t = load_tracks_by_frame(old_m17, max_frame=150)
        new_t = load_tracks_by_frame(new_m17, max_frame=150)
        img_dir = ROOT / "data/raw/MOT17/train/MOT17-04-FRCNN/img1"
        sample_img = cv2.imread(str(img_dir / "000526.jpg"))
        if sample_img is not None:
            h, w = sample_img.shape[:2]
            scale = 960 / max(1, w)
            pw, ph = int(round(w * scale)), int(round(h * scale))
            writer = cv2.VideoWriter(
                str(OUT / "compare_mot17_04.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (pw * 2, ph),
            )
            for f in range(1, 151):
                img = cv2.imread(str(img_dir / f"{525 + f:06d}.jpg"))
                left = draw_panel(img, old_t.get(f, []), "Origin: YOLO11s(MOT17) 640 + B0",
                                  f"MOT17 HOTA 45.96 | MOTA 40.51 | Frame {f} (det={len(old_t.get(f, []))})")
                right = draw_panel(img, new_t.get(f, []), m17_title,
                                   f"{m17_stats} | Frame {f} (det={len(new_t.get(f, []))})")
                combo = np.hstack([cv2.resize(left, (pw, ph)), cv2.resize(right, (pw, ph))])
                writer.write(combo)
                if f == 100:
                    cv2.imwrite(str(OUT / "compare_mot17_04.png"), combo)
            writer.release()

    # MOT20-02 frame 100
    old_m20 = ROOT / "runs/detector_modes/MOT20/global640/trackers/B0/data/MOT20-02.txt"
    exp_e_m20 = ROOT / "runs/exp_e/eval/MOT20/P3_fastcond/trackers/P3/data/MOT20-02.txt"
    new_m20 = exp_e_m20 if exp_e_m20.exists() else ROOT / "runs/exp_b/eval/MOT20/global960/P3_fastcond/trackers/P3/data/MOT20-02.txt"
    m20_title = "Exp E: YOLO11m(CH+MOT17) 960 + FastP3" if exp_e_m20.exists() else "Exp A+B: YOLO11s(CH+MOT17) 960 + FastP3"
    m20_stats = "MOT20 HOTA 51.86 | MOTA 73.52" if exp_e_m20.exists() else "MOT20 HOTA 51.51 | MOTA 72.38"
    if old_m20.exists() and new_m20.exists():
        old_t = load_tracks_by_frame(old_m20, max_frame=105)
        new_t = load_tracks_by_frame(new_m20, max_frame=105)
        img = cv2.imread(str(ROOT / "data/raw/MOT20/train/MOT20-02/img1/000100.jpg"))
        if img is not None:
            h, w = img.shape[:2]
            scale = 960 / max(1, w)
            pw, ph = int(round(w * scale)), int(round(h * scale))
            left = draw_panel(img, old_t.get(100, []), "Origin: YOLO11s(MOT17) 640 + B0",
                              f"MOT20 HOTA 17.80 | MOTA 16.86 | Frame 100 (det={len(old_t.get(100, []))})")
            right = draw_panel(img, new_t.get(100, []), m20_title,
                               f"{m20_stats} | Frame 100 (det={len(new_t.get(100, []))})")
            combo = np.hstack([cv2.resize(left, (pw, ph)), cv2.resize(right, (pw, ph))])
            cv2.imwrite(str(OUT / "compare_mot20_02.png"), combo)


def write_report(rows):
    lines = [
        "# DLIA_MOT Final Experimental Progression Summary",
        "",
        "| Stage | Configuration | MOT17 HOTA | MOT17 IDF1 | MOT17 MOTA | MOT17 IDSW | MOT20 HOTA | MOT20 MOTA | FPS | Mean ms | P95 ms | Peak Alloc / Res MiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        mem = f"{r['peak_alloc_mib']} / {r['peak_res_mib']}" if r["peak_alloc_mib"] else ""
        lines.append(
            f"| {r['stage']} | {r['label']} | {r['MOT17_HOTA']} | {r['MOT17_IDF1']} | {r['MOT17_MOTA']} | {r['MOT17_IDSW']} "
            f"| {r['MOT20_HOTA']} | {r['MOT20_MOTA']} | {r['FPS']} | {r['mean_ms']} | {r['p95_ms']} | {mem} |"
        )
    lines.extend([
        "",
        "## Visual Artifacts",
        "",
        "- [MOT17 HOTA vs FPS Pareto](pareto_mot17.png)",
        "- [MOT17 & MOT20 Progression Bars](progression_bars.png)",
        "- [Per-Stage Latency Breakdown](latency_breakdown.png)",
        "- [MOT17-04 Side-by-Side Comparison PNG](compare_mot17_04.png) and [MP4](compare_mot17_04.mp4)",
        "- [MOT20-02 Side-by-Side Comparison PNG](compare_mot20_02.png)",
    ])
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = build_summary_rows()
    if rows:
        write(OUT / "summary.csv", rows)
    render_charts(rows)
    render_side_by_side()
    write_report(rows)
    print("Saved final summary under", OUT, flush=True)


if __name__ == "__main__":
    main()
