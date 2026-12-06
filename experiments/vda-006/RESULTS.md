# VDA-006. How many pre-cut references to keep

One Colab Tesla T4 evaluated all integers `K=0–31` across four constructed cut directions, covering 7,680 target-frame evaluations. Each transition started a fresh stream. On frames 2–20, the policy used the `K` most recent pre-cut frames in `K` history positions. Direct pre-cut reads ended at frame 21.

The development rule constrained the mean temporal error increase to 2% over full reset, then selected the smallest `K` within one percentage point of the best depth improvement. The constrained optimum was 21 and the locked recommendation was 20. At `K=20`, mean AbsRel fell 18.96% and temporal MAE rose 0.70% relative to full reset. The per-direction sets of low-error choices had no intersection. Relative to full official retention, `K=20` increased first-20-frame temporal error in all four directions.

At the same eight occupied positions, repeating the last pre-cut frame yielded 1.19–16.74% higher AbsRel across the four cut directions than using eight distinct frames. At `K≤12`, the intervention replaced duplicate startup entries throughout the 19-frame transition. `K=20` began displacing a distinct new frame at target frame 13.

The locked `K=20` improvement did not replicate on the independent pair. In crowd2 → removing a non-obstructing box, AbsRel rose from 0.07542 to 0.14703 (+94.96%) and temporal MAE rose 12.56% relative to full reset. This limits the development recommendation to the tested clips and slot ordering.

There were 144 separate timing replays. In the transition, `K=20` retained 169.47 MiB of old records and peaked at 715.15 MiB allocated, versus 535.77 MiB for full reset. Full-stream peaks were 760.85 and 761.88 MiB, respectively.

[Development response curve](evidence/average_curve.csv) · [Frozen recommendation](evidence/recommendation_lock.json) · [Held-out quality](evidence/holdout_quality.csv) · [Natural-continuity controls](evidence/natural_quality.csv) · [Same-device resources](evidence/resources.csv) · [Verification](evidence/verification.json)
