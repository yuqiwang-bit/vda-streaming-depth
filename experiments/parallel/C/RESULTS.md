# C. Spatial gating benchmark results

C missed the joint development threshold. Both errors remained close to the official baseline in `kidnapping_box`. In `person_tracking`, depth-change MAE fell by 0.047% and AbsRel rose by 2.267%. The frozen criterion requires at least a 2% decrease in one error and at most a 2% increase in the other on each window.

Each row compares the official and C replays on the same Colab Tesla T4 over 20 frames. Latency includes gating and full decoding. Memory is PyTorch peak allocation.

| Bonn window | AbsRel ↓ | Depth-change MAE ↓ (m) | Mean latency (ms) | P50 (ms) | P95 (ms) | Peak allocation (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| kidnapping_box | 0.060236 → 0.060242 (+0.010%) | 0.056034 → 0.056052 (+0.031%) | 82.11 → 93.32 | 81.83 → 90.85 | 83.84 → 102.51 | 963.90 → 966.11 |
| person_tracking | 0.086944 → 0.088915 (+2.267%) | 0.050282 → 0.050258 (−0.047%) | 83.24 → 83.44 | 82.66 → 83.04 | 84.83 → 87.55 | 980.74 → 981.79 |

On real Bonn frames, all-one weights reproduced the official depth and cache exactly. Nonuniform gating changed inverse depth by up to 0.155258 with the same encoding and cache. All 40 evaluated frames received spatially varying weights. The two clips downweighted 276 and 301 grid entries out of 320 each. C read the same reference IDs as the official baseline, with one encode and one decode per frame and eight upstream attention calls per decode.

The calibration prefix matched exactly. An independent audit recomputed both errors from saved predictions and Bonn ground truth and checked latency, reference indices, and gating records.

C ran after B on `runtimes/vda-dec01-bc-t4r` and reused B's verified assets. Process 4503 exited successfully. Latency covers only the two short development windows.

[Complete results](c-run/results/summary.json) · [Frame-by-frame audit and real-frame gate checks](c-run/audit_c.json) · [Run configuration](c-run/method_config.json) · [Raw depth manifest](c_export_manifest.json)
