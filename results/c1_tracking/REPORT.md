# C1 detector ablation with ByteTrack

On all 2,659 held-out MOT17 frames, fine-tuning improved HOTA by 3.4184
points and reduced misses by 11,715. The combined improvement depended
on MOT17-04. Six of seven sequences had lower HOTA after fine-tuning.

| Metric | COCO YOLO11s | MOT17 YOLO11s | Change |
|---|---:|---:|---:|
| HOTA | 42.5429 | 45.9613 | +3.4184 |
| IDF1 | 50.2705 | 53.5181 | +3.2476 |
| MOTA | 36.5345 | 40.5129 | +3.9784 |
| DetA | 34.345 | 45.168 | +10.823 |
| AssA | 53.239 | 47.761 | −5.478 |
| Matched boxes | 23,062 | 34,777 | +11,715 |
| False positives | 3,114 | 12,186 | +9,072 |
| Misses | 30,980 | 19,265 | −11,715 |
| ID switches | 204 | 697 | +493 |

Both arms used the same sequence boundaries, GT and stock ByteTrack with
no ReID. The detector used 640-pixel inference, person class 0, confidence
0.10, NMS IoU 0.70 and a cap of 300. No parameters were tuned in this
experiment. The COCO run used the pinned [Ultralytics checkpoint](https://huggingface.co/Ultralytics/YOLO11/tree/8b8ac7d).
The fine-tuned arm uses the previously verified B0 run and matches the
checkpoint hash in its configuration. See [input hashes](manifest.json).

The original [detection experiment](../../runs/c1_detector_summary.json)
reported mAP50 of 0.6254 before and 0.7653 after fine-tuning, with
mAP50–95 of 0.3692 and 0.4579. This study adds the paired tracking comparison.
The mAP values come from the previous experiment.

![Paired tracking changes by sequence](comparison.png)

MOT17-04 contributed nearly 45% of the valid pedestrian boxes. Its HOTA
increased by 9.90 points. In the descriptive [re-evaluation without 04](without_04.csv),
HOTA fell from 42.21 to 39.59, and IDF1 fell from 51.44 to 46.87.
The full test split remains the main result. The switch totals also reflect
different coverage and output lifetimes. Together with the drop in AssA,
they show that better detection coverage coincided with worse association.

## Reproduce

Run from the repository root with the original B0 results under
`runs/b0/test/all` and the MOT17 images in place.

```powershell
curl.exe --fail --location https://huggingface.co/Ultralytics/YOLO11/resolve/8b8ac7d/yolo11s.pt --output yolo11s.pt
.venv/Scripts/python run_c1_tracking.py --weights-source https://huggingface.co/Ultralytics/YOLO11/resolve/8b8ac7d/yolo11s.pt
.venv/Scripts/python verify_b0.py runs/c1_tracking/coco
.venv/Scripts/python plot_c1_tracking.py
```

All seven rendered COCO sequences passed frame, GT and track-format
verification. The existing 21 tests passed on the local Phase 2 checkout.
The reference MOT17 tracks are in [the locked B0 results](../association/B0/tracks).
