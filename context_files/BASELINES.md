# Baselines and experiment modes

The runnable quantitative reference is [run_bonn_baseline.py](../experiments/baseline/run_bonn_baseline.py). Use the [root-level reproduction commands](ENVIRONMENT.md) for frozen relative VDA-S at input size 518. The saved 110-frame Bonn run covers paired indices 30–139. It reports AbsRel 0.061881, δ1 0.995267 and adjacent-frame depth-change MAE 0.031094 m. [Saved aggregate](../experiments/baseline/results/bonn_metrics.json) · [Frame records](../experiments/baseline/results/bonn_frames.json)

| Team mode | Reference policy | Cut policy | Implementation status at setup |
| --- | --- | --- | --- |
| E0 | Fixed | Disabled | Official reference available. Shared-engine equivalent and parity check pending. |
| E1 | Local | Disabled | Planned. The [first-anchor probe](../experiments/anchor-probe/README.md) is a single-event prototype. |
| E2 | Fixed per shot | Automatic | Planned. |
| E3 | Local | Automatic | Planned combined mode. Reset has priority over replacement. |
| E4 | Periodic | Disabled | Planned timing control. |
| E5 | Global | Disabled | Planned descriptor control. |
| E6 | Fixed per shot | Oracle | Planned known-cut diagnostic, first reset test for B and C. |

A records real invocations here as modes become available. E0 parity compares raw arrays, frame count/order and cache IDs from untouched upstream and the shared engine on identical inputs through warm-up and eviction. Record precision, device, tolerance, maximum/mean difference and both revisions. C repeats the check on the evaluation GPU before comparing methods.

The original baseline fits one inverse-depth scale and shift across its whole clip. The [earlier parallel study](../experiments/parallel/RESULTS.md) fits on 30 pre-intervention official frames and shares that fit across branches. Keep these results labeled by protocol. Adjacent-frame depth-change MAE uses pixelwise changes in meters. Pose-reprojected TAE requires a separate validated implementation and camera geometry. Optional E7 and other extensions are described in PROJECT_CONTEXT.md §6.
