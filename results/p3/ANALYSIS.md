# Do motion correction and appearance protection complement each other?

**Only on some measures.** P3 had the fewest switches, but also the lowest
HOTA and IDF1. The main tracking metric does not support a general advantage
from combining the two changes.

|Method|HOTA|IDF1|MOTA|IDSW|FP|FN|Frag|Same ID after visibility dip|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|B0|45.9613|53.5181|40.5129|697|12186|19265|818|27/96|
|B1|45.9745|53.4269|37.9908|707|14068|18736|912|31/96|
|P1|45.8664|53.4065|38.0056|698|14049|18756|915|29/96|
|P2|45.2965|53.2068|38.9105|696|13492|18826|883|27/96|
|P3|45.1655|52.8474|38.8217|681|13485|18896|879|28/96|

## Paired effects

The comparison uses 2,659 frames from seven MOT17 sequences. B1 is the
reference for the two-factor comparison because P1, P2 and P3 all use
OSNet. B0 is the ByteTrack baseline without OSNet.
Scores are combined by TrackEval rather than averaged across sequences.

- **Switches.** Motion alone reduced 707 switches by 9 and protection
  alone by 11. Adding these reductions predicts 687. P3 produced 681,
  six fewer than that prediction. Fragmentation also fell by seven
  more than the additive prediction, though B0 had fewer fragments.
- **Accuracy.** P3 versus B1 changed HOTA by −0.8090 points and IDF1 by
  −0.5795. Their interactions were −0.0229 and −0.3390. P3 gained 0.8309
  MOTA points over B1 but trailed P2 by 0.0888. It missed 160 more boxes
  than B1. Fewer switches alone cannot establish better identity tracking.
- **Sequence sensitivity.** Only MOT17-04 and MOT17-13 had favorable
  switch interactions (−9 and −3). On 04, P3 still had 160 switches
  against B1's 157. Excluding 04 reverses the count interaction from
  −6 to +3. On 13, P3 improved on both standalone methods (44 versus
  50 and 49). On 10, P3 saved 23 switches over B1 but the interaction
  was +1. A large absolute gain and a favorable interaction are distinct.

## Visibility and motion

The [96 pre-existing visibility dips](visibility_events.csv) gave P3
28 same-ID recoveries, 36 different IDs, 23 missing before and 9 missing
after. P3 exceeded P2 by one recovery and trailed P1 by one and B1 by three.

For the [joint diagnostic](joint_events.csv), estimate motion from consecutive
GT centers using the same causal P1 rules, independently of tracker outputs.
Include an event if at least one interior frame was classified as turn or
stop from preceding observations. The 37 turn and 34 stop events overlap.
In their 64-event union, same-ID counts were 13, 18, 15, 15 and 14 for
B0 through P3 respectively. P3 did not outperform either single change there.

These are descriptive results from one temporal split. Visibility dips may
include truncation, and camera motion can affect estimated states. Repeated
events from the same person are correlated. The interaction is scale-dependent
and is not a significance test. No general occlusion recovery gain is established.
