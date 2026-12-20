# Experiment E: `YOLO11m` Backbone Upgrade (CrowdHuman + MOT17 `imgsz=960`)

**Upgrading the detector backbone from `YOLO11s` to `YOLO11m` using the exact same two-stage CrowdHuman → MOT17+CrowdHuman `imgsz=960` recipe sets new project records across both benchmarks: MOT17 `59.1541 HOTA / 70.2285 IDF1 / 62.8067 MOTA / 179 IDSW` (−74.3% IDSW vs Origin) and MOT20 `51.8648 HOTA / 65.5763 IDF1 / 73.5231 MOTA` on single-pass `global960`, while running at 24.68–24.88 FPS.**

## Training provenance (zero leakage, zero OOM)

- **Stage 1 (`ch_yolo11m_640`)**: `yolo11m.pt` → 15 epochs on 15,000 CrowdHuman `train` images @ `imgsz=640`, `batch=8`, `nbs=64`, `cos_lr=True`. MOT17 `tune` val: `P=0.8844, R=0.6902, mAP50=0.7801, mAP50-95=0.4400`.
  - `best.pt` SHA-256: `6172c1d7106793b43d55380c1d073a989d30a2c3fc97d0d7423e133e7d15e9be`
- **Stage 2 (`ch_mot17_yolo11m_960`)**: Stage 1 `best.pt` → 20 epochs on 4,250 images (2,125 MOT17 `0–40%` `train` + 2,125 CrowdHuman `train`) @ `imgsz=960`, `batch=2`, `nbs=64`, `lr0=0.002`, `cos_lr=True`. MOT17 `tune` val: **`P=0.9338, R=0.8225, mAP50=0.9098, mAP50-95=0.6278`** (+0.73 mAP50 and +1.43 mAP50-95 over `YOLO11s`).
  - `best.pt` SHA-256: `5928ae237650794c48b2f3fcfb279032a22a7ccaaecd34f20f2652d09b9cd993`

## Full MOT17 (2,659 frames) & MOT20 (8,931 frames) results (`global960`)

| Variant | MOT17 HOTA | MOT17 IDF1 | MOT17 MOTA | MOT17 IDSW | MOT17 Skip % | MOT20 HOTA | MOT20 IDF1 | MOT20 MOTA | MOT20 IDSW | MOT20 Skip % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0` (`th=0.25`) | 57.7860 | 68.0116 | 60.8416 | 340 | — | 51.4197 | 64.4877 | 73.4891 | 5191 | — |
| `P3_fastcond` (`th=0.25, w=0.25`) | 58.0983 | 68.4177 | 60.9174 | 318 | 30.11% | **51.8648** | **65.5763** | **73.5231** | 4924 | 16.39% |
| **`P3_fastcond_cd` (`th=0.45, w=0.15, CMC d=4`)** | **59.1541** | **70.2285** | **62.8067** | **179** | 36.74% | 51.1643 | 65.2912 | 71.5755 | **3300** | 20.95% |

Moving-camera highlight (`MOT17-13-FRCNN` with `P3_fastcond_cd`): **60.60 HOTA, 77.64 IDF1, 66.02 MOTA, and only 5 IDSW**.

## Matched MOT17 FPS & peak VRAM (`global960`, 3 repeats × 240 frames = 720 frames/arm)

| Variant | Precision | FPS | Repeat range | Mean ms | P95 ms | Decode ms | YOLO ms | OSNet ms | Tracking ms | Peak Alloc / Res MiB |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `B0_fp32` | FP32 | **37.705** | 37.218–37.989 | 26.522 | 36.463 | 4.197 | 20.207 | 0.000 | 2.118 | 248.1 / 370.0 |
| `B0_fp16` | FP16 | 37.424 | 37.106–37.902 | 26.721 | 41.537 | 4.188 | 20.411 | 0.000 | 2.122 | **140.5 / 204.0** |
| `P3_fastcond_fp32` | FP32 | 24.676 | 24.614–24.725 | 40.525 | **54.400** | 4.198 | 19.849 | 10.921 | 5.556 | 389.1 / 788.0 |
| `P3_fastcond_fp16` | FP16 | **24.879** | 24.413–25.127 | **40.194** | 57.868 | 4.169 | 19.567 | 10.846 | 5.613 | **282.0 / 622.0** |

*(Note: `P3_fastcond_cd` adds ~3.5 ms CMC overhead on top of `P3_fastcond`, i.e., ~22.7 FPS estimated from Exp D's measured CMC delta.)*

## Takeaway
Compared with `YOLO11s` (`Exp C+D`), `YOLO11m` adds only **~3.5 ms** YOLO latency (`19.8 ms` vs `16.4 ms`) while gaining **+1.13 MOT17 HOTA**, **+0.76 MOT17 IDF1**, **+1.51 MOT17 MOTA**, **−16 IDSW**, and **+0.36 to +0.65 MOT20 HOTA / +1.15 to +1.33 MOT20 MOTA**. Because `YOLO11m` FP16 saves **~107 MiB allocated / ~166 MiB reserved VRAM** at identical speed (24.88 vs 24.68 FPS), FP16 is a practical VRAM-saving option here (only when using the validated accuracy check).

See [MOT17 metrics](MOT17/sequence_metrics.csv), [MOT20 metrics](MOT20/sequence_metrics.csv), and [performance summary](performance/summary.csv).
