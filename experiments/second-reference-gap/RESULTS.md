# Completed second-reference interval and compact-cache study

**The sweep completed 480 fixed-interval frame evaluations.** The two Bonn RGB-D windows had no shared passing interval. The study stopped the adaptive quality branch at development and verified the compact fixed-35 cache. Resident cache storage fell by **14.29%** with identical predictions, reference IDs, and newly written layer states on the two evaluated windows. [Run summary](results/summary.json) · [Colab reproduction](README.md)

## Frozen evaluation and equivalence

The study used VDA-S at input size 518 with CUDA autocast FP16 and frozen model weights. RGB-D pairs used a 20 ms tolerance. Every third pair was sampled. The two 20-frame evaluation windows started at zero-based sampled frames 56 and 113. Each sequence shared one scale and shift fitted to the 30 official inverse-depth predictions immediately before intervention. Adjacent-frame depth-change MAE includes the intervention boundary and uses pixels with valid ground truth in both frames. [Frozen study configuration](study_config.json) · [Model and dataset provenance](common/protocol.json)

Official and historical Method B each ran twice on the same Colab Tesla T4. Repeated runs had zero maximum absolute inverse-depth difference. Fixed 41 matched official and fixed 35 matched B on every evaluated frame, including the reference IDs, both against the same-device runs and against the archive. Fixed 35 reproduced the B trajectory with one encode and one decode per frame. [Equivalence gate](results/fixed/gate.json) · [Fixed-interval run configuration](results/fixed/run_config.json)

## Fixed-interval sweep

Each trajectory started from the common official prefix. At each frame it read the first frame, the configured `t−k` reference, and the 29 most recent frames, then committed its own new state. Parentheses show changes relative to the official replay.

| Interval k | Box AbsRel | Box depth-change MAE (m) | Tracking AbsRel | Tracking depth-change MAE (m) | Tracking passes |
| ---: | ---: | ---: | ---: | ---: | :---: |
| Official | 0.060236 | 0.056034 | 0.086944 | 0.050282 | |
| 30 | 0.059842 (−0.654%) | 0.056031 (−0.006%) | 0.083865 (−3.541%) | 0.050538 (+0.509%) | Yes |
| 31 | 0.059890 (−0.574%) | 0.056060 (+0.046%) | 0.083843 (−3.567%) | 0.050673 (+0.778%) | Yes |
| 32 | 0.059937 (−0.497%) | 0.055987 (−0.085%) | 0.083882 (−3.521%) | 0.050477 (+0.388%) | Yes |
| 33 | 0.059972 (−0.438%) | 0.055959 (−0.135%) | 0.084037 (−3.343%) | 0.050264 (−0.035%) | Yes |
| 34 | 0.060045 (−0.318%) | 0.055950 (−0.151%) | 0.084381 (−2.947%) | 0.049969 (−0.623%) | Yes |
| 35 | 0.060098 (−0.230%) | 0.056000 (−0.061%) | 0.084816 (−2.447%) | 0.050060 (−0.441%) | Yes |
| 36 | 0.060157 (−0.132%) | 0.056055 (+0.037%) | 0.085230 (−1.971%) | 0.050186 (−0.191%) | No |
| 37 | 0.060218 (−0.031%) | 0.055913 (−0.216%) | 0.085574 (−1.575%) | 0.050514 (+0.462%) | No |
| 38 | 0.060258 (+0.037%) | 0.056036 (+0.002%) | 0.085848 (−1.260%) | 0.050582 (+0.597%) | No |
| 39 | 0.060268 (+0.052%) | 0.056018 (−0.028%) | 0.086128 (−0.938%) | 0.050529 (+0.491%) | No |
| 40 | 0.060253 (+0.029%) | 0.056096 (+0.111%) | 0.086504 (−0.505%) | 0.050405 (+0.244%) | No |
| 41 | 0.060236 (0.000%) | 0.056034 (0.000%) | 0.086944 (0.000%) | 0.050282 (0.000%) | No |

The verifier checked frame indices, reference IDs, and encode and decode counts on all 480 fixed-interval frames. Recalculation from saved predictions and Bonn ground-truth PNGs reproduced both error metrics for all 14 trajectories per window with a maximum discrepancy of zero. [Per-window metrics](results/fixed/metrics.csv) · [Delivery verification](results/fixed/delivery_verification.json) · [AbsRel curve](results/fixed/absrel_by_interval.png) · [Depth-change MAE curve](results/fixed/temporal_change_mae_m_by_interval.png)

In `person_tracking`, intervals 30–35 passed and `k=31` gave the largest AbsRel improvement (3.567%). In `kidnapping_box`, the largest AbsRel and depth-change MAE improvements were 0.654% at `k=30` and 0.216% at `k=37`, respectively. The prescribed ranking selected `k=30` as the fixed comparator. The threshold required at least one error to fall by 2% and the other to increase by at most 2% in each window. The Box window missed this threshold for every interval, so the motion and holdout stages were skipped. The experiment covers a constant interval within each window. The effect of changing the interval within a window remains open. [Development decision](results/fixed/decision.json)

## Same-device timing

Synchronized latency includes reference selection, concatenation, inference, and returning the depth result. Each row covers 20 evaluation frames on the T4. Fixed 35 matched B's predictions while reducing mean latency from 120.65 to 77.14 ms in Box and from 109.77 to 83.12 ms in Tracking.

| Bonn window | Branch | Mean / P50 / P95 latency (ms) | Peak PyTorch allocation (MiB) |
| --- | --- | ---: | ---: |
| `kidnapping_box` | Official | 80.56 / 80.20 / 84.05 | 963.90 |
| `kidnapping_box` | B, two decodes | 120.65 / 111.10 / 126.75 | 1232.04 |
| `kidnapping_box` | Fixed 35 | 77.14 / 77.85 / 78.76 | 965.05 |
| `kidnapping_box` | Fixed 30 | 84.41 / 83.73 / 89.65 | 965.05 |
| `person_tracking` | Official | 76.50 / 76.42 / 78.13 | 980.74 |
| `person_tracking` | B, two decodes | 109.77 / 109.57 / 111.93 | 1249.49 |
| `person_tracking` | Fixed 35 | 83.12 / 83.08 / 84.70 | 980.74 |
| `person_tracking` | Fixed 30 | 79.93 / 80.07 / 81.35 | 980.74 |

[Same-device timing JSON](results/fixed/same_card_timing.json)

## Scale-and-shift diagnosis

The diagnostic fits a positive scale and offset to the first five archived intervention frames and applies them to the next 15 frames. The fixed fit left a larger inverse-depth residual MAE in both windows. In `person_tracking`, the AbsRel improvement against official changed from 4.130% to 4.579% after correction. The fitted affine model leaves that improvement unexplained. The identity check had zero differences and the known-transform control had a maximum reconstruction error of about `1.78 × 10⁻¹⁴`. [Diagnostic results and plots](scale/RESULTS.md)

## Compact fixed-35 cache

Both variants used the same official prefix, a fixed second reference at `t−35`, and one decode. The full cache retained 42 records. The compact variant kept the first frame and 35 most recent frames. Across both windows, all 40 inverse-depth predictions and read IDs matched exactly. All 320 newly written layer fingerprints matched in SHA-256, shape, and dtype. Resident cache storage fell from **373,180,416 to 319,868,928 bytes (14.29%)** in both windows.

| Bonn window | Cache records | Resident cache bytes | Steady-state mean / P50 / P95 (ms) | Warmup-inclusive mean / P50 / P95 (ms) | Steady-state peak (MiB) | Warmup-inclusive peak (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `kidnapping_box` | 42 | 373,180,416 | 82.35 / 82.16 / 84.62 | 113.87 / 83.34 / 93.82 | 963.90 | 963.90 |
| `kidnapping_box` | 36 | 319,868,928 | 77.22 / 77.09 / 79.04 | 76.55 / 76.78 / 78.44 | 910.74 | 957.78 |
| `person_tracking` | 42 | 373,180,416 | 80.63 / 80.54 / 82.04 | 80.63 / 80.53 / 83.35 | 980.74 | 980.74 |
| `person_tracking` | 36 | 319,868,928 | 82.65 / 82.36 / 85.05 | 82.23 / 82.04 / 85.68 | 921.27 | 977.86 |

Steady-state peak allocation declined in both windows. Mean steady-state latency declined in Box and increased in Tracking. The measurements are specific to two short windows on one GPU. The compact comparison establishes storage savings and equivalence under this configuration. [Compact verification and measurements](results/compact/summary.json) · [Compact run configuration](results/compact/run_config.json) · [Reproduction](compact/README.md)
