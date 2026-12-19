"""Preregistered out-of-sample validation of P1_C_imm_v2 (locked at commit f1a6a5c).

Dataset: MOT17 first 40% (2,125 frames across 7 sequences), NEVER used for any
tracking/IMM hyperparameter selection.
Detector: Stage-1 CrowdHuman-only YOLO11m (runs/detect/ch_yolo11m_640/weights/best.pt)
at imgsz=960, conf=0.1, iou=0.7, classes=[0], max_det=300, OSNet conf>=0.25.
Pass criterion (preregistered): combined HOTA delta >= +0.3 AND >= 4/7 sequences improve.
"""
import copy
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.trackers.utils.gmc import GMC

from detector_strengthening import DATA as MOT17_DATA
from exp_p1_final import FinalProp1Tracker, seq_fps_any
from exp_p1_v2 import evaluate_rich
from fast_reid import FastEncoder
from optimize import write
from run_b0 import prepare_gt
from run_b1 import ROOT, Boxes, digest

WEIGHTS = ROOT / "runs/detect/ch_yolo11m_640/weights/best.pt"
RUNS = ROOT / "runs/exp_p1_val40"
OUT = ROOT / "results/exp_p1_val40"
IMGSZ = 960
OSNET_CONF = 0.25
CODE_COMMIT = "f1a6a5c"
BENCHMARK_NAME = "val40_ch11m960"
VARIANTS = ("B1_CMC", "P1_C_imm_v2")

SEQ_SPECS = (
    ("MOT17-02-FRCNN", 240),
    ("MOT17-04-FRCNN", 420),
    ("MOT17-05-FRCNN", 334),
    ("MOT17-09-FRCNN", 210),
    ("MOT17-10-FRCNN", 261),
    ("MOT17-11-FRCNN", 360),
    ("MOT17-13-FRCNN", 300),
)
assert sum(n for _, n in SEQ_SPECS) == 2125, "MOT17 first 40% must sum to 2,125 frames"


def ensure_val40_cache(cfg, exp_c, exp_d):
    assert cfg["conf"] == 0.1, f"Unexpected conf: {cfg['conf']}"
    assert cfg["iou"] == 0.7, f"Unexpected iou: {cfg['iou']}"
    assert cfg["classes"] == [0], f"Unexpected classes: {cfg['classes']}"
    assert cfg["max_det"] == 300, f"Unexpected max_det: {cfg['max_det']}"
    assert exp_d["downscale"] == 4, f"Unexpected downscale: {exp_d['downscale']}"

    cache_dir = RUNS / "cache_ch11m_960"
    warp_dir = RUNS / f"warps_ch11m_960_d{exp_d['downscale']}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    warp_dir.mkdir(parents=True, exist_ok=True)
    flag = cache_dir / "ready.json"
    if flag.exists():
        print(f"[cache] ready flag exists: {flag}", flush=True)
        return cache_dir, warp_dir

    if not WEIGHTS.exists():
        raise FileNotFoundError(f"Missing weights: {WEIGHTS}")
    weights_sha256 = digest(WEIGHTS)
    print(f"[cache] weights={WEIGHTS} sha256={weights_sha256}", flush=True)

    th = exp_c["P3_fastcond"]["track_high_thresh"]
    pred_opts = {k: cfg[k] for k in ("conf", "iou", "classes", "max_det")}
    detector = YOLO(str(WEIGHTS))
    encoder = FastEncoder("cuda:0", precision="fp16", use_cuda_graph=True)
    cv2.setNumThreads(2)

    for name, n in SEQ_SPECS:
        npz_path = cache_dir / f"{name}.npz"
        warp_path = warp_dir / f"{name}.npy"
        if npz_path.exists() and warp_path.exists():
            print(f"[cache] skip existing {name} ({n})", flush=True)
            continue
        img_dir = MOT17_DATA / name / "img1"
        gmc = GMC(method="sparseOptFlow", downscale=exp_d["downscale"])
        boxes_list, feats_list = [], []
        warps = np.zeros((n, 2, 3), dtype=np.float32)
        for i in range(n):
            img_path = img_dir / f"{1 + i:06d}.jpg"
            image = cv2.imread(str(img_path))
            if image is None:
                raise FileNotFoundError(img_path)
            det = detector.predict(
                image, imgsz=IMGSZ, device=0, verbose=False, **pred_opts
            )[0].boxes.cpu().numpy().data.copy()
            det = np.asarray(det, dtype=np.float32).reshape(-1, 6)
            feats = np.asarray(
                encoder(image, Boxes(det, image.shape[:2]), OSNET_CONF),
                dtype=np.float32,
            ).reshape(len(det), -1)
            boxes_list.append(det)
            feats_list.append(feats)
            high = det[det[:, 4] >= th][:, :4] if len(det) else np.empty((0, 4), np.float32)
            try:
                warps[i] = gmc.apply(image, high)
            except Exception:
                warps[i] = np.eye(2, 3, dtype=np.float32)

        feat_dim = next((f.shape[1] for f in feats_list if f.shape[1] > 0), 512)
        boxes_arr = np.concatenate(boxes_list, axis=0) if boxes_list else np.empty((0, 6), np.float32)
        feats_arr = (
            np.concatenate([f if f.shape[1] == feat_dim else np.empty((0, feat_dim), np.float32) for f in feats_list], axis=0)
            if feats_list
            else np.empty((0, feat_dim), np.float32)
        )
        offsets_arr = np.cumsum([0] + [len(b) for b in boxes_list])

        tmp = npz_path.with_suffix(".tmp.npz")
        np.savez(tmp, boxes=boxes_arr, vectors=feats_arr, offsets=offsets_arr)
        tmp.replace(npz_path)

        tmp_w = warp_path.with_suffix(".tmp.npy")
        np.save(tmp_w, warps)
        tmp_w.replace(warp_path)
        print(f"[cache] saved {name} frames={n} dets={len(boxes_arr)} feat_dim={feat_dim}", flush=True)

    meta = {
        "weights_path": "runs/detect/ch_yolo11m_640/weights/best.pt",
        "weights_sha256": weights_sha256,
        "imgsz": IMGSZ,
        "conf": cfg["conf"],
        "iou": cfg["iou"],
        "classes": cfg["classes"],
        "max_det": cfg["max_det"],
        "gmc_downscale": exp_d["downscale"],
        "gmc_high_thresh": th,
        "osnet_conf_thresh": OSNET_CONF,
        "encoder": "FastEncoder(fp16, cuda_graph=True)",
        "frames": sum(n for _, n in SEQ_SPECS),
        "sequences": {name: n for name, n in SEQ_SPECS},
    }
    flag.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    del detector, encoder
    torch.cuda.empty_cache()
    return cache_dir, warp_dir


def eval_variant(cache_dir: Path, warp_dir: Path, base_cfg: dict, variant: str):
    work = RUNS / "eval" / variant
    lengths = {}
    for name, n in SEQ_SPECS:
        lengths[name] = n
        gt_src = MOT17_DATA / name / "gt/gt.txt"
        gt_dst = work / f"gt/{name}/gt/gt.txt"
        prepare_gt(gt_src, gt_dst, 1, n)

        with np.load(cache_dir / f"{name}.npz", allow_pickle=False) as z:
            boxes_all, feats_all, offs = z["boxes"], z["vectors"], z["offsets"]
        assert len(offs) - 1 == n, f"{name}: expected {n} frames in npz, got {len(offs) - 1}"
        warps = np.load(warp_dir / f"{name}.npy")
        assert warps.shape == (n, 2, 3), f"{name}: unexpected warps shape {warps.shape}"

        fps = seq_fps_any("MOT17", name)
        tracker = FinalProp1Tracker(base_cfg, variant=variant, fps=fps)
        dest = work / f"trackers/P1/data/{name}.txt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w") as stream:
            for i in range(n):
                det = boxes_all[offs[i]:offs[i + 1]]
                feat = feats_all[offs[i]:offs[i + 1]]
                tracker.features = feat
                tracker.current_warp = warps[i]
                for x, y, r, b, tid, score, *_ in tracker.update(Boxes(det, (1, 1)), None):
                    stream.write(
                        f"{i + 1},{int(tid)},{x:.4f},{y:.4f},{r - x:.4f},{b - y:.4f},{score:.6f},-1,-1,-1\n"
                    )

    rows = evaluate_rich(work, lengths, "P1", benchmark="MOT17")
    formatted = [
        dict(
            benchmark=BENCHMARK_NAME,
            dataset="MOT17",
            split="train40",
            variant=variant,
            **r,
        )
        for r in rows
    ]
    comb = formatted[-1]
    print(
        f"[{BENCHMARK_NAME}] {variant:12s} | HOTA={comb['HOTA']:6.4f} DetA={comb['DetA']:6.4f} "
        f"AssA={comb['AssA']:6.4f} IDF1={comb['IDF1']:6.4f} MOTA={comb['MOTA']:6.4f} IDSW={comb['IDSW']:5d}",
        flush=True,
    )
    return formatted


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw_cfg = json.loads((ROOT / "results/association/test_inputs.json").read_text())
    assoc_lock = json.loads((ROOT / "results/association/locked.json").read_text())
    exp_c = json.loads((ROOT / "results/exp_c/locked.json").read_text())
    exp_d = json.loads((ROOT / "results/exp_d/locked.json").read_text())
    p3 = exp_c["P3_fastcond"]

    cfg_m = copy.deepcopy(raw_cfg)
    cfg_m["tracker"]["track_high_thresh"] = p3["track_high_thresh"]
    cfg_m["tracker"]["new_track_thresh"] = p3["new_track_thresh"]
    cfg_m["weight"] = p3["weight"]
    cfg_m["policy"] = assoc_lock["policy"]

    cache_dir, warp_dir = ensure_val40_cache(raw_cfg, exp_c, exp_d)
    weights_sha256 = json.loads((cache_dir / "ready.json").read_text())["weights_sha256"]

    all_rows = []
    by_var = {}
    for v in VARIANTS:
        rows = eval_variant(cache_dir, warp_dir, cfg_m, v)
        all_rows.extend(rows)
        by_var[v] = {r["sequence"]: r for r in rows}

    write(OUT / "comparison.csv", all_rows)

    b1_map = by_var["B1_CMC"]
    imm_map = by_var["P1_C_imm_v2"]
    per_seq_deltas = {}
    for name, n in SEQ_SPECS:
        b1, imm = b1_map[name], imm_map[name]
        per_seq_deltas[name] = {
            "frames": n,
            "b1_HOTA": b1["HOTA"],
            "imm_HOTA": imm["HOTA"],
            "delta_HOTA": round(imm["HOTA"] - b1["HOTA"], 4),
            "delta_DetA": round(imm["DetA"] - b1["DetA"], 4),
            "delta_AssA": round(imm["AssA"] - b1["AssA"], 4),
            "delta_IDF1": round(imm["IDF1"] - b1["IDF1"], 4),
            "delta_MOTA": round(imm["MOTA"] - b1["MOTA"], 4),
            "delta_IDSW": int(imm["IDSW"] - b1["IDSW"]),
            "improved_HOTA": bool(imm["HOTA"] > b1["HOTA"]),
        }

    comb_b1 = b1_map["COMBINED_SEQ"]
    comb_imm = imm_map["COMBINED_SEQ"]
    combined_delta_hota = round(comb_imm["HOTA"] - comb_b1["HOTA"], 4)
    seq_wins = int(sum(1 for d in per_seq_deltas.values() if d["improved_HOTA"]))
    passed = bool(combined_delta_hota >= 0.3 and seq_wins >= 4)

    summary = {
        "benchmark": BENCHMARK_NAME,
        "code_commit": CODE_COMMIT,
        "weights_path": "runs/detect/ch_yolo11m_640/weights/best.pt",
        "weights_sha256": weights_sha256,
        "imgsz": IMGSZ,
        "osnet_conf_thresh": OSNET_CONF,
        "tracker_cfg": {
            "track_high_thresh": cfg_m["tracker"]["track_high_thresh"],
            "new_track_thresh": cfg_m["tracker"]["new_track_thresh"],
            "weight": cfg_m["weight"],
            "policy": cfg_m["policy"],
            "gmc_downscale": exp_d["downscale"],
        },
        "preregistered_rule": {
            "min_combined_delta_hota": 0.3,
            "min_improved_sequences": 4,
            "total_sequences": 7,
        },
        "combined_delta_HOTA": combined_delta_hota,
        "combined_delta_DetA": round(comb_imm["DetA"] - comb_b1["DetA"], 4),
        "combined_delta_AssA": round(comb_imm["AssA"] - comb_b1["AssA"], 4),
        "combined_delta_IDF1": round(comb_imm["IDF1"] - comb_b1["IDF1"], 4),
        "combined_delta_MOTA": round(comb_imm["MOTA"] - comb_b1["MOTA"], 4),
        "combined_delta_IDSW": int(comb_imm["IDSW"] - comb_b1["IDSW"]),
        "seq_wins": seq_wins,
        "passed": passed,
        "per_seq_deltas": per_seq_deltas,
        "rows": all_rows,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== PREREGISTERED VAL40 RESULT ===")
    print(f"VERDICT: {'PASS' if passed else 'FAIL'} | COMBINED dHOTA={combined_delta_hota:+.4f} (need >= +0.3) | seq_wins={seq_wins}/7 (need >= 4/7)")
    print(f"{'sequence':16s} {'frames':>6s} {'B1_HOTA':>8s} {'IMM_HOTA':>8s} {'dHOTA':>8s} {'dAssA':>8s} {'dIDF1':>8s} {'dMOTA':>8s} {'dIDSW':>6s}")
    for name, _ in SEQ_SPECS:
        d = per_seq_deltas[name]
        print(
            f"{name:16s} {d['frames']:6d} {d['b1_HOTA']:8.4f} {d['imm_HOTA']:8.4f} "
            f"{d['delta_HOTA']:+8.4f} {d['delta_AssA']:+8.4f} {d['delta_IDF1']:+8.4f} "
            f"{d['delta_MOTA']:+8.4f} {d['delta_IDSW']:+6d}"
        )
    print(
        f"{'COMBINED_SEQ':16s} {2125:6d} {comb_b1['HOTA']:8.4f} {comb_imm['HOTA']:8.4f} "
        f"{combined_delta_hota:+8.4f} {summary['combined_delta_AssA']:+8.4f} "
        f"{summary['combined_delta_IDF1']:+8.4f} {summary['combined_delta_MOTA']:+8.4f} "
        f"{summary['combined_delta_IDSW']:+6d}"
    )


if __name__ == "__main__":
    main()
