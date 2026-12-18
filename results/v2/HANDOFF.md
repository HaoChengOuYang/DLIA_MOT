# v2 GPU handoff (for the RTX 3080 Ti teammate)

Run everything from the repository root on branch `opt/v2`, with the existing `.venv`.
Each step ends with a pass check. Copy the listed outputs to the shared drive.

## 0. Files we need from your machine first (shared drive, no git)

- `data/raw/MOT17/train/MOT17-{02,04,05,09,10,11,13}-FRCNN/`: the full folders. The
  official server is very slow for us.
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

## 2. Detector scoring, mode lock and caches

(Filled in when `detector_v2.py` is ready.)
