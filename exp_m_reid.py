"""Exp M (#4): Upgrade ReID backbone from osnet_x1_0 to osnet_ain_x1_0 (MSMT17) on fixed YOLO11m detections."""
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
import torchvision.ops as tv_ops

from detector_modes import CHUNK, load_chunk, sequences
from detector_strengthening import DATA as MOT17_DATA, windows
from eval_b0 import evaluate
from exp_h_acc import EnhancedCMCConditionalTracker, load_locks
from optimize import write
from run_b1 import ROOT, Boxes

AIN_PY_URL = "https://raw.githubusercontent.com/KaiyangZhou/deep-person-reid/master/torchreid/models/osnet_ain.py"
AIN_WT_URL = (
    "https://huggingface.co/kaiyangzhou/osnet/resolve/main/"
    "osnet_ain_x1_0_msmt17_256x128_amsgrad_ep50_lr0.0015_coslr_b64_fb10_softmax_labsmth_flip_jitter.pth"
)
AIN_PY_PATH = ROOT / "third_party/osnet/osnet_ain.py"
AIN_WT_PATH = ROOT / "runs/osnet/osnet_ain_x1_0_msmt17.pth"
RUNS = ROOT / "runs/exp_m_reid"
OUT = ROOT / "results/exp_m_reid"


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_osnet_ain():
    AIN_PY_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not AIN_PY_PATH.is_file():
        print("[download] osnet_ain.py", flush=True)
        urllib.request.urlretrieve(AIN_PY_URL, AIN_PY_PATH)
    AIN_WT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not AIN_WT_PATH.is_file():
        print("[download] osnet_ain_x1_0_msmt17.pth", flush=True)
        urllib.request.urlretrieve(AIN_WT_URL, AIN_WT_PATH)
    return sha256_file(AIN_WT_PATH)


def load_osnet_ain_model(device="cuda:0"):
    import importlib.util
    spec = importlib.util.spec_from_file_location("osnet_ain_mod", str(AIN_PY_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    state = torch.load(AIN_WT_PATH, map_location="cpu", weights_only=True)
    # Handle checkpoint wrapped in dict or DataParallel prefix
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    clean = {}
    for k, v in state.items():
        clean[k.replace("module.", "")] = v
    n_cls = clean["classifier.weight"].shape[0] if "classifier.weight" in clean else 1041
    model = mod.osnet_ain_x1_0(num_classes=n_cls, pretrained=False)
    model.load_state_dict(clean, strict=True)
    return model.to(device=device, dtype=torch.float16).eval()


class FastOSNetAINEncoder:
    """GPU roi_align + FP16 fixed-bucket CUDA Graph encoder for osnet_ain_x1_0."""

    def __init__(self, device="cuda:0", buckets=(8, 16, 32)):
        self.device = torch.device(device)
        self.dtype = torch.float16
        self.buckets = tuple(sorted(buckets))
        self.max_bucket = self.buckets[-1]
        self.model = load_osnet_ain_model(device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=self.dtype)[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=self.dtype)[None, :, None, None]
        self.graphs = {}
        pool = None
        for b in self.buckets:
            static_in = torch.zeros((b, 3, 256, 128), device=self.device, dtype=self.dtype)
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(device=self.device))
            with torch.cuda.stream(s), torch.inference_mode():
                for _ in range(3):
                    _ = torch.nn.functional.normalize(self.model(static_in).float())
            torch.cuda.current_stream(device=self.device).wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool), torch.inference_mode():
                static_out = torch.nn.functional.normalize(self.model(static_in).float())
            if pool is None:
                pool = g.pool()
            self.graphs[b] = (g, static_in, static_out)
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def encode_boxes(self, image, boxes_xyxy_conf, threshold=0.25):
        n = len(boxes_xyxy_conf)
        features = np.zeros((n, 512), np.float32)
        if not n:
            return features
        selected = np.flatnonzero(boxes_xyxy_conf[:, 4] >= threshold)
        if not len(selected):
            return features
        h, w = image.shape[:2]
        xyxy = boxes_xyxy_conf[selected, :4].astype(np.float32)
        x1 = np.clip(np.floor(xyxy[:, 0]), 0, w - 1)
        y1 = np.clip(np.floor(xyxy[:, 1]), 0, h - 1)
        x2 = np.clip(np.ceil(xyxy[:, 2]), 0, w)
        y2 = np.clip(np.ceil(xyxy[:, 3]), 0, h)
        mask = (x2 > x1) & (y2 > y1)
        if not np.any(mask):
            return features
        valid_idx = selected[mask]
        rois = np.stack([np.zeros(mask.sum(), np.float32), x1[mask], y1[mask], x2[mask], y2[mask]], axis=1)
        img_t = torch.from_numpy(image).to(self.device)
        img_f = img_t.flip(-1).permute(2, 0, 1).unsqueeze(0).to(torch.float32).div_(255.0)
        crops = tv_ops.roi_align(img_f, torch.from_numpy(rois).to(self.device), output_size=(256, 128), aligned=True)
        crops = ((crops.to(self.dtype) - self.mean) / self.std).contiguous()
        chunks = []
        for start in range(0, len(crops), self.max_bucket):
            ch = crops[start:start + self.max_bucket]
            k = len(ch)
            bucket = next(b for b in self.buckets if b >= k)
            g, static_in, static_out = self.graphs[bucket]
            static_in[:k].copy_(ch)
            g.replay()
            chunks.append(static_out[:k].cpu().numpy())
        features[valid_idx] = np.concatenate(chunks, axis=0)
        return features


def eval_split(tag, split, dataset, seq_specs, det_feat_loader, warp_dir, kw):
    cfg, assoc_lock, fast_lock, exp_c, _ = load_locks()
    p3 = exp_c["P3_fastcond"]
    work = RUNS / "eval" / split / tag
    arm_cache = work / "arm_rows.json"
    if arm_cache.exists():
        return json.loads(arm_cache.read_text())

    lengths = {name: n for name, n in seq_specs}
    gt_base = ROOT / ("runs/b0/tune/all" if split == "tune" else "runs/b0/test/all" if dataset == "MOT17" else "runs/mot20")
    for name in lengths:
        gt = Path(f"gt/{name}/gt/gt.txt")
        (work / gt).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(gt_base / gt, work / gt)

    t_cfg = json.loads(json.dumps(cfg))
    t_cfg["tracker"]["track_high_thresh"] = p3["track_high_thresh"]
    t_cfg["tracker"]["new_track_thresh"] = p3["new_track_thresh"]
    t_cfg["weight"] = p3["weight"]
    for name, n in seq_specs:
        tracker = EnhancedCMCConditionalTracker(
            t_cfg, clear_iou=fast_lock["clear_iou"], refresh_stride=fast_lock["refresh_stride"],
            conditional=True, gmc=None, base_th=p3["track_high_thresh"], base_w=p3["weight"],
            dense_th=0.25, dense_w=0.25, **kw
        )
        tracker.policy_name = assoc_lock["policy"]
        warps = np.load(warp_dir / f"{name}.npy")
        dest = work / "trackers/P3/data" / f"{name}.txt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w") as stream:
            for idx, det, feat in det_feat_loader(name, n):
                tracker.features = feat
                tracker.current_warp = warps[idx]
                for x, y, r, b, tid, score, *_ in tracker.update(Boxes(det, (1, 1)), None):
                    stream.write(f"{idx + 1},{int(tid)},{x:.4f},{y:.4f},{r - x:.4f},{b - y:.4f},{score:.6f},-1,-1,-1\n")

    rows = [dict(split=split, dataset=dataset, variant=tag, **r) for r in evaluate(work, lengths, "P3", benchmark=dataset)]
    arm_cache.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    comb = [r for r in rows if r["sequence"] == "COMBINED_SEQ"][0]
    print(f"[{split}] {tag:28s} | HOTA={comb['HOTA']:.4f} IDF1={comb['IDF1']:.4f} MOTA={comb['MOTA']:.4f} IDSW={comb['IDSW']}", flush=True)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    wt_sha = ensure_osnet_ain()
    encoder = None
    cv2.setNumThreads(2)

    # 1. Re-extract features on MOT17 tune (fixed yolo11m 960 detections)
    tune_det_dir = ROOT / "runs/exp_h/tune_cache_m_960"
    tune_feat_dir = RUNS / "features/tune"
    tune_feat_dir.mkdir(parents=True, exist_ok=True)
    times_ms = []
    for name, n, first in windows("tune"):
        out_f = tune_feat_dir / f"{name}.npz"
        if out_f.exists():
            continue
        if encoder is None:
            encoder = FastOSNetAINEncoder("cuda:0")
        with np.load(tune_det_dir / f"{name}.npz", allow_pickle=False) as z:
            dets, offs = z["boxes"], z["offsets"]
        feats = []
        img_dir = MOT17_DATA / name / "img1"
        for i in range(n):
            img = cv2.imread(str(img_dir / f"{first + i:06d}.jpg"))
            t0 = perf_counter()
            f = encoder.encode_boxes(img, dets[offs[i]:offs[i + 1]], 0.25)
            torch.cuda.synchronize()
            times_ms.append(1000.0 * (perf_counter() - t0))
            feats.append(f)
        np.savez(out_f, vectors=np.concatenate(feats), offsets=offs)
        print(f"[ain tune feat] {name} ({n})", flush=True)

    mean_reid_ms = round(float(np.mean(times_ms)), 3) if times_ms else None

    def tune_base_loader(name, n):
        with np.load(tune_det_dir / f"{name}.npz", allow_pickle=False) as z:
            d, f, o = z["boxes"], z["vectors"], z["offsets"]
        for i in range(n):
            yield i, d[o[i]:o[i + 1]], f[o[i]:o[i + 1]]

    def tune_ain_loader(name, n):
        with np.load(tune_det_dir / f"{name}.npz", allow_pickle=False) as zd, np.load(tune_feat_dir / f"{name}.npz", allow_pickle=False) as zf:
            d, o, f = zd["boxes"], zd["offsets"], zf["vectors"]
        for i in range(n):
            yield i, d[o[i]:o[i + 1]], f[o[i]:o[i + 1]]

    tune_specs = [(name, n) for name, n, _ in windows("tune")]
    tune_w = ROOT / "runs/exp_h/tune_warps_m_960_d4"
    kw = {"density_switch": 35, "nsa_kalman": True}

    t_base = [r for r in eval_split("osnet_x1_0_d35_nsa", "tune", "MOT17", tune_specs, tune_base_loader, tune_w, kw) if r["sequence"] == "COMBINED_SEQ"][0]
    t_ain = [r for r in eval_split("osnet_ain_x1_0_d35_nsa", "tune", "MOT17", tune_specs, tune_ain_loader, tune_w, kw) if r["sequence"] == "COMBINED_SEQ"][0]
    write(OUT / "tune.csv", [t_base, t_ain])

    ain_pass = t_ain["HOTA"] >= t_base["HOTA"] or t_ain["IDF1"] > t_base["IDF1"]
    print(f"[tune compare] x1_0 HOTA={t_base['HOTA']:.4f} IDF1={t_base['IDF1']:.4f} vs ain HOTA={t_ain['HOTA']:.4f} IDF1={t_ain['IDF1']:.4f} pass={ain_pass}", flush=True)

    mot17_rows = []
    mot20_rows = []
    if ain_pass:
        for ds in ("MOT17", "MOT20"):
            det_root = ROOT / f"runs/exp_e/cache/{ds}/960"
            feat_root = RUNS / f"features/{ds}"
            feat_root.mkdir(parents=True, exist_ok=True)
            seqs = sequences(ds)
            for name, n, first, images in seqs:
                for lo in range(0, n, CHUNK):
                    cnt = min(CHUNK, n - lo)
                    out_f = feat_root / f"{name}_{lo + 1:06}.npz"
                    if out_f.exists():
                        continue
                    if encoder is None:
                        encoder = FastOSNetAINEncoder("cuda:0")
                    b, _, o = load_chunk(det_root / f"{name}_{lo + 1:06}.npz", cnt)
                    feats = []
                    for j in range(cnt):
                        img = cv2.imread(str(images / f"{first + lo + j:06d}.jpg"))
                        feats.append(encoder.encode_boxes(img, b[o[j]:o[j + 1]], 0.25))
                    tmp = out_f.with_suffix(".tmp.npz")
                    np.savez(tmp, vectors=np.concatenate(feats) if sum(len(f) for f in feats) else np.empty((0, 512), np.float32), offsets=o)
                    tmp.replace(out_f)
                print(f"[ain {ds} feat] {name} ({n})", flush=True)

            def make_loader(dr, fr):
                def load(nm, n):
                    for lo in range(0, n, CHUNK):
                        cnt = min(CHUNK, n - lo)
                        b, _, o = load_chunk(dr / f"{nm}_{lo + 1:06}.npz", cnt)
                        with np.load(fr / f"{nm}_{lo + 1:06}.npz", allow_pickle=False) as zf:
                            f = zf["vectors"]
                        for j in range(cnt):
                            yield lo + j, b[o[j]:o[j + 1]], f[o[j]:o[j + 1]]
                return load

            res = eval_split(
                "osnet_ain_x1_0_d35_nsa",
                "test" if ds == "MOT17" else "mot20",
                ds,
                [(nm, n) for nm, n, _, _ in seqs],
                make_loader(det_root, feat_root),
                ROOT / f"runs/exp_e/warps/{ds}_d4",
                kw,
            )
            if ds == "MOT17":
                mot17_rows.extend(res)
            else:
                mot20_rows.extend(res)

        write(OUT / "mot17_metrics.csv", mot17_rows)
        write(OUT / "mot20_metrics.csv", mot20_rows)

    (OUT / "summary.json").write_text(json.dumps({
        "osnet_ain_weights_sha256": wt_sha,
        "mean_reid_ms_tune_full_encode": mean_reid_ms,
        "ain_pass_tune": ain_pass,
        "tune_base": t_base,
        "tune_ain": t_ain,
        "mot17_combined": [r for r in mot17_rows if r["sequence"] == "COMBINED_SEQ"],
        "mot20_combined": [r for r in mot20_rows if r["sequence"] == "COMBINED_SEQ"],
    }, indent=2), encoding="utf-8")
    print(f"Saved {OUT / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
