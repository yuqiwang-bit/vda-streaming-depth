# VDA-008. Quality–cost Pareto frontier

The completed run compared natural updates with different history budgets (A), post-reset old/new allocation (B), and long-reference updates (C) on one Colab Tesla T4. The development set used four constructed hard-cut directions and two natural streams. The benchmark verified 822 development timing replays and 36 independent-footage timing replays. Quality uses target frames 1–20. The common target-history cost window uses frames 2–60.

`H` counts history positions read in addition to the current frame. `K` counts pre-cut positions read during the transition. Lower AbsRel and adjacent-frame depth-change MAE indicate lower error. Relative changes are computed against same-device A31 within each direction before averaging. Peak allocation is the maximum observed PyTorch allocated memory across directions and repetitions.

## Representative points on development cuts

| Method | Role | AbsRel change | Depth-change MAE change | Mean ms/frame | Peak MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| A31 | Quality | 0.00% | 0.00% | 80.26 | 765.50 |
| A08 | Speed | +20.39% | +13.36% | 66.25 | 670.89 |
| A18 | Intermediate timing | +13.44% | +4.21% | 73.35 | 684.95 |

The selection rule chose a quality point by the larger of the two mean error changes, a speed point among the timing ties at the minimum, and an intermediate point with distinguishable latency differences to both. The four-metric frontier uses both errors, mean latency, and peak allocation. The figure plots AbsRel and latency and identifies membership in both frontiers. [Development candidates](evidence/candidates.csv) · [Paired timing](evidence/paired_speed.csv) · [Selection lock](evidence/representative_lock.json)

![Development quality–cost frontiers for hard cuts and natural streams](evidence/pareto_frontiers.png)

## Independent footage

The selections were locked before scoring `rgbd_bonn_person_tracking2` and `rgbd_bonn_placing_nonobstructing_box2`. The clips supplied two constructed hard cuts and two original continuous sequences. The hard-cut temporal metric excludes the artificial cut transition. The natural metric includes the real transition.

| Group | Method | AbsRel change vs A31 | Depth-change MAE change vs A31 | Mean ms/frame | Peak MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| Hard cuts | A31 | 0.00% | 0.00% | 81.10 | 765.50 |
| Hard cuts | A08 | +31.74% | +14.90% | 67.05 | 670.89 |
| Hard cuts | A18 | +24.01% | +9.35% | 74.02 | 684.95 |
| Natural streams | A31 | 0.00% | 0.00% | 81.09 | 765.50 |
| Natural streams | A08 | +13.36% | +5.30% | 66.91 | 681.49 |
| Natural streams | A18 | +15.18% | +2.65% | 73.79 | 695.00 |

On independent hard cuts, A18 remained 7.08 ms/frame faster than A31, with larger error increases than on the development cuts. On the held-out natural streams A08 had lower AbsRel than A18, reversing their development ordering. A18 retained the smaller temporal error. [Held-out candidates](evidence/holdout/candidates.csv) · [Rank changes](evidence/holdout/rank_change.csv)

## Findings by policy family

- **A, natural updates.** A27 reduced development hard-cut target-window peak by 6.20 MiB relative to A28 while raising AbsRel by 0.81% and temporal MAE by 0.18%. The paired timing differences ranged from −0.81 to +0.35 ms/frame, a timing tie by the recorded rule. The shared prefix constrained whole-stream peak, so the target-window saving did not carry over to the full stream. [Budget curve](evidence/a_budget_curve.csv)
- **B, old/new allocation.** All 29 mixes at `H=28` had higher mean temporal MAE than same-budget natural update A28. `K=20` reduced mean AbsRel by 4.71% and increased temporal MAE by 16.89% against A28. Against same-budget full reset, its changes were −19.53% and +3.23%. The per-direction quality CSV covers all four directions at each of the 29 allocations. [H=28 quality grid](evidence/h28_quality.csv)
- **C, long-reference updates.** The locked EMA with `α=0.9` increased development hard-cut mean AbsRel by 1.40% and temporal MAE by 0.07% relative to keeping the most recently evicted frame. On natural streams both errors fell slightly relative to that eviction baseline, while they rose by 2.71% and 0.50% against A31. The first evicted frame from the new scene became readable only at target frame 43. The main 20-frame cut window therefore used a summary of the old scene. The `α=1` control reproduced all 720 A31 frames, read order, and eight-layer writes. [C quality](evidence/c_quality.csv) · [EMA parity](evidence/c_ema_parity.json)

The frontier describes fixed policies under the measured windows and device. It documents quality and cost tradeoffs for the tested footage. [Frozen configuration](evidence/frontier_config.json) · [Run summary](evidence/summary.json) · [Endpoint reuse verification](evidence/endpoint_reuse_verification.json) · [Run verification](evidence/verification.json) · [Completion audit](evidence/completion_audit.json)
