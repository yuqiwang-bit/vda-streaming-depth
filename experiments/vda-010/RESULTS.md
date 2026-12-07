# VDA-010. Delayed history selection after a scene cut

The benchmark tested whether observing three target frames improves the history decision. Both delayed probes display A28 for frames 1–3 and can switch to the independently advanced reset branch at frame 4. F1 uses first-frame features. F3 adds alignment residuals and temporal changes from tracked RGB points. R0 resets immediately, R4 always switches at frame 4, and O09 replays the frozen VDA-009 policy.

J averages the relative changes in AbsRel and adjacent-frame depth-change MAE against A28 within each direction. Lower is better. The primary window spans target frames 1–20 and includes the displayed frame 3→4 transition.

## Independent hard cuts

The policies were locked before scoring two pairs of independent recordings in both directions. F1 and F3 kept A28 in all four directions and scored 0.00 J. F3 beat both F1 and A28 in zero directions. Every tested immediate and delayed reset candidate had positive J on these four cuts, leaving zero hindsight gain over A28 in this evaluation. O09 made two harmful switches and averaged +7.94 J. [Primary verdict](evidence/primary_verdict.json) · [Per-direction quality](evidence/holdout_event_quality.csv) · [Held-out hindsight comparisons](evidence/holdout_delay_oracle_events.csv)

| Policy | Mean J | Mean work per frame (ms) | Peak allocation (MiB) |
| --- | ---: | ---: | ---: |
| A28 | 0.00 | 77.96 | 745.0 |
| F1 | 0.00 | 82.18 | 759.2 |
| F3 | 0.00 | 83.15 | 759.2 |
| O09 | +7.94 | 78.11 | 745.0 |

F3 added 5.19 ms/frame of mean work relative to A28 and 0.97 ms/frame relative to F1. Timing used 96 interleaved, 120-frame replays on one Tesla T4. [Quality and timing](evidence/quality_cost.csv) · [Decision and availability timing](evidence/decision_delays.csv)

## Development and natural continuity

On development clips, the hindsight gains averaged 7.19 points with immediate selection and 7.62 with delayed selection. On four natural streams with forced decision boundaries, F1 and F3 each made one harmful switch and averaged +7.00 J. O09 made two harmful switches and averaged +11.56 J. These controls show the cost of invoking the tested policies on continuous footage. [Development hindsight comparisons](evidence/development_delay_oracle_events.csv) · [Natural-stream quality](evidence/natural_event_quality.csv) · [Policy lock](evidence/delay_policy_lock.json) · [Verification](evidence/verification.json)
