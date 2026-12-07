# VDA-009. Can the first frame select a history policy?

The study held target frames fixed and exchanged the preceding footage across 12 development directions. A28 continues the 28-position history, R0 resets at the first target frame, and R18 restarts and reads 18 pre-cut positions on frames 2–20. The primary score J is the mean of the percentage changes in AbsRel and adjacent-frame depth-change MAE against A28. Lower is better.

Changing the prefix changed the best action for three of four targets, for both the two-action and three-action sets. On development clips, a hindsight choice for each prefix–target pair scored −7.68 J with A28 and R0 and −7.69 with R18 added. The best fixed action was A28. [Prefix–target matrix](evidence/development_target_prefix_matrix.csv) · [Development oracle](evidence/development_oracle_summary.csv)

## Locked first-frame probe

The probe compared continued and reset predictions from one encoding and required a predicted gain of at least 5 J points to switch. It selected A28 in both directions of the final held-out pair, balloon tracking 2 and placing a non-obstructing box 3. The held-out probe and the development-selected fixed action both scored 0.00 J, while the per-direction hindsight choice averaged −16.55 J. Counting the probe on frames 1–20 added 0.32 ms/frame on average with unchanged measured peak allocation. [Policy lock](evidence/probe_policy_lock.json) · [Held-out decisions](evidence/holdout_probe_results.json) · [Held-out timing](evidence/holdout_quality_cost.csv)

On the separate migration pair, R18 increased temporal error in both directions relative to A28, while the AbsRel change reversed sign. In the EMA timing comparison, updating every frame made target history readable at frame 2 versus frame 43 for eviction-triggered updates. The comparison also changed how often the summary absorbed frames and how much it overlapped with the recent-history queue. [Migration contrasts](evidence/migration_R18_contrasts.csv) · [EMA quality and cost](evidence/ema_quality_cost.csv) · [Verification](evidence/verification.json)
