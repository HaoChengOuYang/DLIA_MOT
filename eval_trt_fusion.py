"""Evaluate locked full-image and small-person fusion with TensorRT FP16."""
import argparse
import json
import shutil
import subprocess

import tensorrt

from eval_tile_fusion import CONTAINMENT, Gate, OUT as PT_RESULTS, read, settings, supplement, text_digest
from eval_tiles import FULL, WEIGHTS, WEIGHT_SHA, Mode, cv2, grid, run_mode, split_inputs, stitch, torch
from optimize import write
from run_b0 import YOLO
from run_b1 import ROOT, digest


WORK = ROOT / "runs/trt_fusion"
OUT = ROOT / "results/trt_fusion"
EXPORTS = {"full": (1, 736, 1280), "tiles": (4, 448, 768)}


def build_engines():
    if not torch.cuda.is_available() or digest(WEIGHTS) != WEIGHT_SHA:
        raise RuntimeError("CUDA and the locked YOLO11m checkpoint are required")
    paths = {}
    for name, (batch, height, width) in EXPORTS.items():
        folder = WORK / "engines" / name
        folder.mkdir(parents=True, exist_ok=True)
        source = folder / "model.pt"
        engine = source.with_suffix(".engine")
        stamp = folder / "engine.json"
        config = dict(weights_sha256=WEIGHT_SHA, trt=tensorrt.__version__, batch=batch,
                      shape=[height, width], quantize=16, dynamic=True, workspace=2)
        if not stamp.exists():
            shutil.copyfile(WEIGHTS, source)
            exported = YOLO(str(source)).export(format="engine", imgsz=(height, width), batch=batch,
                                               device=0, quantize=16, workspace=2, dynamic=True, nms=False)
            if engine.resolve() != ROOT.joinpath(exported).resolve():
                raise RuntimeError(f"Unexpected export path: {exported}")
            stamp.write_text(json.dumps(dict(**config, engine_sha256=digest(engine)), indent=2))
        if json.loads(stamp.read_text()) != dict(**config, engine_sha256=digest(engine)):
            raise ValueError(f"Engine metadata mismatch: {engine}")
        paths[name] = engine
        torch.cuda.empty_cache()
    return paths


def infer(model, source, size, options):
    results = model.predict(source, imgsz=size, rect=True, device=0, verbose=False, **options)
    return [result.boxes.cpu().numpy().data for result in results]


def verify_input_shapes(engines, tile_mode, options):
    pt = YOLO(str(WEIGHTS))
    full, tile = (YOLO(str(engines[k]), task="detect") for k in ("full", "tiles"))
    seen, rows = set(), []
    for split in ("test", "mot20"):
        for name, _, first, directory in split_inputs(split)[2]:
            path = directory / f"{first:06d}.jpg"
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(path)
            h, w = image.shape[:2]
            if (h, w) in seen:
                continue
            seen.add((h, w))
            crops = [image[y:b, x:r] for x, y, r, b in grid(w, h, tile_mode)]
            for kind, model, source, size in (("full", full, image, FULL.imgsz),
                                               ("tiles", tile, crops, tile_mode.imgsz)):
                pt.predict(source, imgsz=size, rect=True, device=0, quantize=16, verbose=False, **options)
                det = infer(model, source, size, options)
                images = source if isinstance(source, list) else [source]
                native = [x.shape for x in pt.predictor.pre_transform(images)]
                deployed = [x.shape for x in model.predictor.pre_transform(images)]
                if native != deployed or len(det) != len(images):
                    raise RuntimeError(f"Engine preprocessing mismatch: {name}/{kind}")
                rows.append(dict(sequence=name, kind=kind, batch=len(images), height=native[0][0], width=native[0][1]))
    write(OUT / "input_shapes.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()
    engines = build_engines()
    if args.export_only:
        return
    torch.set_num_threads(1)
    cv2.setNumThreads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    lock_path = PT_RESULTS / "locked.json"
    lock = json.loads(lock_path.read_text())
    tile_mode = Mode(**lock["tile_mode"])
    gate = Gate(**lock["gate"])
    if lock["contained_fraction"] != CONTAINMENT:
        raise ValueError("Unexpected fusion containment setting")
    cfg, assoc, fast, downscale, shared = settings(lock, lock["detector"])
    protocol = dict(**shared, backend="tensorrt", tensorrt=tensorrt.__version__, gate=vars(gate),
                    tile_mode=vars(tile_mode), fusion_lock_sha256=text_digest(lock_path),
                    engines={name: digest(path) for name, path in engines.items()})
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    verify_input_shapes(engines, tile_mode, lock["detector"])
    torch.cuda.empty_cache()
    quality, scores, memory = [], [], []
    for split in ("test", "mot20"):
        for mode in (FULL, gate):
            full_model = YOLO(str(engines["full"]), task="detect")
            tile_model = YOLO(str(engines["tiles"]), task="detect") if mode is gate else None

            def detect(_yolo, image, _mode, options):
                full = infer(full_model, image, FULL.imgsz, options)[0]
                if tile_model is None or len(full) >= options["max_det"]:
                    return full
                height, width = image.shape[:2]
                regions = grid(width, height, tile_mode)
                crops = [image[y:b, x:r] for x, y, r, b in regions]
                tiled = stitch(infer(tile_model, crops, tile_mode.imgsz, options), regions,
                               width, height, options["max_det"])
                return supplement(full, tiled, gate, options["max_det"])

            log_path = WORK / f"{split}_{mode.tag}_gpu.csv"
            with log_path.open("a") as gpu_log:
                sampler = subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu=memory.used",
                                            "--format=csv,noheader,nounits", "-lms", "100"],
                                           stdout=gpu_log, creationflags=subprocess.CREATE_NO_WINDOW)
                try:
                    rows, metrics = run_mode(split, mode, (cfg, assoc, fast, downscale, protocol),
                                             True, work_root=WORK, detect=detect)
                finally:
                    sampler.terminate()
                    sampler.wait()
            del full_model, tile_model
            torch.cuda.empty_cache()
            quality.extend(dict(backend="tensorrt", **r) for r in rows)
            scores.extend(dict(backend="tensorrt", **r) for r in metrics)
            samples = [int(line) for line in log_path.read_text().splitlines() if line.strip().isdigit()]
            memory.append(dict(split=split, mode=mode.tag, samples=len(samples),
                               peak_device_used_mib=max(samples) if samples else None))
            write(OUT / "device_memory.csv", memory)
            write(OUT / "recall_performance.csv", quality)
            write(OUT / "trackeval.csv", scores)
    compare(quality, scores)


def compare(quality, scores):
    parity = []
    for file, actual, fields in (
        ("recall_performance.csv", quality, ("small_recall_pct", "fps", "peak_reserved_mib")),
        ("trackeval.csv", scores, ("HOTA", "IDF1", "MOTA", "IDSW")),
    ):
        lookup = {(r["split"], r["mode"]): r for r in read(PT_RESULTS / file)
                  if r["sequence"] == "COMBINED_SEQ"}
        for row in actual:
            if row["sequence"] != "COMBINED_SEQ":
                continue
            base = lookup[row["split"], row["mode"]]
            if int(base["frames"]) != row["frames"]:
                raise ValueError("Baseline frame count mismatch")
            for field in fields:
                before, after = float(base[field]), float(row[field])
                parity.append(dict(split=row["split"], mode=row["mode"], metric=field,
                                   pytorch=before, tensorrt=after, delta=round(after - before, 6)))
    write(OUT / "parity.csv", parity)


if __name__ == "__main__":
    main()
