# v2 GPU handoff (for the RTX 3080 Ti teammate)

Run everything from the repository root on branch `opt/v2`, with the existing `.venv`.
Each step ends with a pass check. Copy the listed outputs to the shared drive.

## 0. Files we need from your machine first (shared drive, no git)

- `data/raw/MOT17/train/MOT17-{02,04,05,09,10,11,13}-FRCNN/`: only `gt/gt.txt` and
  `seqinfo.ini` from each folder, keeping the same layout. We do not download the
  images. Image-based CPU jobs (the CMC cache, section 3) run on your machine.
- `runs/b0/tune/all/` and `runs/b0/test/all/`: `detections/`, `gt/`, `lengths.json` and
  `config.json`.
- `runs/b1/tune/all/` and `runs/b1/test/all/`: `embeddings/` and `config.json`.
- `runs/mot20/cache/`, plus `data/raw/MOT20/train/*/gt/` and `data/raw/MOT20/train/*/seqinfo.ini`.

## 1. Detector training: main and control

1. **Get CrowdHuman** from the official CrowdHuman page:
   - Download `CrowdHuman_train01.zip`, `CrowdHuman_train02.zip`, `CrowdHuman_train03.zip`
     and `annotation_train.odgt`.
   - Unzip all three into `data/raw/CrowdHuman/`, so that the images end up in
     `data/raw/CrowdHuman/Images/*.jpg`.
   - Put `annotation_train.odgt` in `data/raw/CrowdHuman/`.
2. **Build the datasets:**

   ```powershell
   .venv\Scripts\python.exe prepare_v2.py mot17
   .venv\Scripts\python.exe prepare_v2.py crowdhuman
   ```

   Pass check:
   - the MOT17 line prints `train` 2125, `tune` 532 and `test` 2659 images, with label
     counts at least 45794 / 12461 / 54039;
   - CrowdHuman prints about 15000 images;
   - `data/mot17_v2.yaml` and `data/crowdhuman_mot17.yaml` exist.
3. **Train the control first** (short), then the main detector:

   ```powershell
   .venv\Scripts\python.exe train_v2.py --data mot17
   .venv\Scripts\python.exe train_v2.py --data crowdhuman_mot17
   ```

   If CUDA runs out of memory, add `--batch 8` and tell us.

   Pass check: each run ends with `DONE runs/detect/v2_<data>_960/weights/best.pt <sha256>`,
   and `results/v2/detector/train_<data>.json` exists.

**Send back:** both `best.pt` files and both `train_*.json` files.

## 2. Detector scoring, mode lock and caches (after both trainings finish)

Weights:
- `OLD=runs/detect/mot17_yolo11s/weights/best.pt`
- `CTRL=runs/detect/v2_mot17_960/weights/best.pt`
- `MAIN=runs/detect/v2_crowdhuman_mot17_960/weights/best.pt`

1. **Score all three detectors on tune and test, all three modes.** Scoring uses
   TrackEval-consistent ignores.

   ```powershell
   foreach ($w in @("runs/detect/mot17_yolo11s/weights/best.pt","runs/detect/v2_mot17_960/weights/best.pt","runs/detect/v2_crowdhuman_mot17_960/weights/best.pt")) { foreach ($s in "tune","test") { .venv\Scripts\python.exe detector_v2.py score --weights $w --split $s } }
   ```

   Pass check: six `results/v2/detector/score_<run>_<split>.csv` files exist.
2. **Lock the inference mode for the main detector** (tune only):

   ```powershell
   .venv\Scripts\python.exe detector_v2.py select --weights runs/detect/v2_crowdhuman_mot17_960/weights/best.pt
   ```

   Pass check: the line starts with `LOCK`, and `results/v2/detector/mode_locked.json`
   exists.
3. **Cache tune and test** with the locked mode (`<M>` = the `mode` field in
   `mode_locked.json`):

   ```powershell
   .venv\Scripts\python.exe detector_v2.py cache --weights runs/detect/v2_crowdhuman_mot17_960/weights/best.pt --mode <M> --split tune --out runs/v2/cache/new/tune
   .venv\Scripts\python.exe detector_v2.py cache --weights runs/detect/v2_crowdhuman_mot17_960/weights/best.pt --mode <M> --split test --out runs/v2/cache/new/test
   .venv\Scripts\python.exe -c "import cache_v2 as c; print({s: sum(len(q.boxes) for q in c.load_split('runs/v2/cache/new/'+s).values()) for s in ('tune','test')})"
   ```

   Pass check: the last line prints `{'tune': 532, 'test': 2659}`.
4. *Optional, if GPU time allows:* cache the control detector on test at `global960` to
   `runs/v2/cache/control/test`.

**Send back:**
- `results/v2/detector/*`
- `runs/v2/cache/new/`
- `runs/v2/cache/control/`, if made.

## 3. CMC caches (CPU only; can run any time, for example while training)

```powershell
.venv\Scripts\python.exe cmc.py --dataset MOT17 --split tune --out runs/v2/cmc/MOT17/tune
.venv\Scripts\python.exe cmc.py --dataset MOT17 --split test --out runs/v2/cmc/MOT17/test
.venv\Scripts\python.exe cmc.py --dataset MOT20 --split all --out runs/v2/cmc/MOT20/all
```

Pass check:
- every line prints `median|t|`, `median|s-1|` and `fallbacks`;
- on MOT17-02, -04 and -09 (fixed cameras), `median|t|` is below 1 px and `median|s-1|` is
  below 0.002.

**Send back:** the whole `runs/v2/cmc/` folder (small NPZ files), plus the printed lines.
