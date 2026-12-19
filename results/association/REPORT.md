# ReID association on MOT17

## Before and after the spatial gate

|Method|HOTA|IDF1|MOTA|ID switches|
|---|---:|---:|---:|---:|
|B0|45.9613 → 45.9613|53.5181 → 53.5181|40.5129 → 40.5129|697 → 697|
|B1|45.9745 → 45.9161|53.4269 → 53.3294|37.9908 → 40.4408|707 → 691|
|P1|45.8664 → 46.1115|53.4065 → 53.6127|38.0056 → 40.3482|698 → 702|
|P2|45.2965 → 45.7802|53.2068 → 54.1261|38.9105 → 40.5555|696 → 636|
|P3|45.1655 → 46.2820|52.8474 → 54.4755|38.8217 → 40.6221|681 → 635|

![Changes relative to each original run](changes.png)

P3 led the five reruns on these four measures. Versus its original run it
produced 1,247 fewer false positives and 320 more misses. It improved HOTA
and IDF1 in four sequences but lost both on 10, 11 and 13. Sequence 02
accounted for 36 of the 46 net switches saved. On 10, IDF1 dropped 5.18
points. See [sequence changes](changes.csv) and [error breakdown](diagnostics.csv).

With the gate, the descriptive interaction P3 − P2 − P1 + B1 was +0.3064
HOTA points, +0.0661 IDF1 points and −12 switches. P3 beat P2 by only one
switch. Both recovered 34 of the same 96 visibility events, up from 28
for original P3. This suggests some complementarity on this split, with
no additional same-ID recoveries in aggregate over gated P2.

## Why adding OSNet had little effect

The same detections can produce different output tracks. ByteTrack
confirmation, recovery and deletion depend on assignment. In the original
test run, B1 raised AssA from 47.761 to 48.513 relative to B0, but DetA
fell from 45.168 to 44.541. HOTA combines association and detection at
each localization threshold. The two changes largely offset each other.
IDTP increased by 598 and IDFN fell by 598, but IDFP rose by 1,813.
Consequently IDF1 fell from 53.5181 to 53.4269. IDFP counts identity
errors and differs from the CLEAR false-positive count.

The original blend could override the spatial cutoff. A spatial cost of
0.90 and cosine similarity of 0.80 give an appearance cost of 0.10 and
a blended cost of 0.70, below the 0.80 threshold. In the original B1 test
replay, 2,074 of 46,732 accepted first-stage links (4.44%) exceeded the
spatial cutoff. Some could be valid recoveries. The count alone does not
identify incorrect links or establish that OSNet descriptors are poor.

## Selection and held-out results

The [ten candidates](tune.csv) were evaluated only on 532 tune frames.
The best combined HOTA was 59.4805 with the spatial gate and weight 0.25.
The centered variant at 0.40 was just 0.0045 points behind and scored higher
on IDF1. The tiny gap does not establish a robust ranking. The [locked
choice](locked.json) kept the original weight. Adding the gate removed
518 above-threshold links in tune, with HOTA rising from 58.1986 and
IDF1 from 68.3923 to 70.0492.

On the 2,659 test frames, gated B1 removed the above-threshold route.
FP fell by 1,812 but FN rose by 504. MOTA rose by 2.4500 points and
switches fell by 16. DetA rose by 0.630 points but AssA fell by 0.845.
IDTP fell by 668, offsetting the reduction in IDFP. HOTA and IDF1 declined
by 0.0584 and 0.0975 points. The filter trades recall for precision.
The evidence supports a more conservative association policy, not an
overall improvement in identity accuracy.

B1 improved both HOTA and IDF1 on 02, 05 and 09 but lost both on 04,
10, 11 and 13. IDF1 rose by 8.08 points on 05 and fell by 3.37 on 10.
These are time splits within the same sequences. The short tune slices
do not represent every test condition. The team had already seen the
original test scores before designing this study. No test score was used
to rank candidates. An independent dataset is needed for confirmation.
