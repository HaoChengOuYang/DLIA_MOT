# C3 OSNet appearance projection adaptation

Both arms start from the same frozen MSMT17 OSNet x1.0 backbone.
We adapt its existing 512-dimensional projection using MOT17 person IDs
and a new training-only classifier. The convolutional layers and BatchNorm
running statistics stay frozen. The published checkpoint contains only
the adapted projection, so inference still requires the existing MSMT17 weights.

## Split and checkpoint selection

We sample valid person GT boxes from the first 40% of each labeled FRCNN
sequence for training and the following 10% for validation. The identity
class key is the sequence and GT ID together. Eligible boxes have
visibility at least 0.45, width at least 8 pixels and height at least 24
pixels before clipping. Select observations at least five frames apart,
then sample up to 12 crops per training identity and eight per tune identity
evenly over the eligible observations. Resize RGB crops to 128 × 256.

The classifier and projection train for eight epochs with cross-entropy
and label smoothing. We choose the trained epoch with the highest tune
retrieval mAP, breaking ties by rank-1 and then earlier epoch. Queries
use their own sequence, with candidates within nine frames excluded.
Queries without a positive are omitted. Epoch zero in the curve is the
unaltered OSNet. Tune retrieval covers sampled GT crops and can include
identities from the same sequences as training.

## Tracking comparison

Once the checkpoint is chosen, both encoders use the original YOLO cache
on the held-out half of each sequence. They use the same candidate crops,
normalization, 512-dimensional descriptors and confidence threshold.
P3 uses the frozen 0.25 gated ReID weight, motion policy and appearance
update policy. No tracker parameter is selected from test results.
The frozen arm uses the archived features, with fresh per-frame encodings
checked for cosine agreement and identical availability. Its replay must
match the archived P3 output row for row. The adapted arm changes only
the projection used to produce the OSNet descriptors.

## Reproduce

Run from the repository root with the existing MOT17 data, B0 test
detections, split-local GT and frozen B1 test embeddings.

```powershell
.venv/Scripts/python train_c3.py
.venv/Scripts/python evaluate_c3.py
```

To evaluate the published checkpoint directly, run only the second command.
See [training settings](training_config.json), [epoch data](training.csv)
and [learning curves](training_curves.png).
