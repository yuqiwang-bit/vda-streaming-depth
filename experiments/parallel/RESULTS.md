# Three cache interventions in frozen VDA-S

A, B, and C completed and passed verification on Colab Tesla T4 GPUs. All three missed the joint quality threshold. B showed the largest single-window improvement, with AbsRel down 2.45% in `person_tracking` and 0.23% in `kidnapping_box`.

## Shared evaluation protocol

The official and method branches used frozen streaming VDA-S, the pinned upstream revision `4f5ae23172ba60fd7bc11ef671cca678842c7072`, input size 518, and CUDA autocast FP16. Each window contains 20 evaluation frames. Fit one inverse-depth scale and shift per sequence to the 30 pre-intervention official frames and ground truth, then share it across branches. All official metrics matched across methods and the maximum paired prefix prediction difference was zero. [Frozen protocol](common/protocol.json)

A used its original T4. B and C ran sequentially in separate processes on a replacement T4. B's evaluation and verification finished on December 1 at 23:49:48 Beijing time. C started at 23:50:58 and reused B's verified assets. Collection of B's outputs overlapped C's run. Each method's latency is compared to its own same-device official replay.

## Measured results

Each arrow goes from the official baseline to the method. Parentheses show relative changes, with negative values denoting lower error. Depth-change MAE compares adjacent-frame depth changes at pixels with valid ground truth in both frames. Latency includes feature processing, decisions, decoding, CUDA synchronization, and the depth return. Memory is peak PyTorch allocation within the evaluation window.

| Method | Bonn development window | AbsRel ↓ | Depth-change MAE ↓ (m) | Mean latency (ms) | P50 / P95 latency (ms) | Peak allocation (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A · Spatial coverage | `kidnapping_box` | 0.060236 → 0.060215 (−0.036%) | 0.056034 → 0.056079 (+0.081%) | 86.13 → 84.96 | 87.59 → 83.56 / 92.61 → 88.46 | 963.90 → 1226.48 |
| A · Spatial coverage | `person_tracking` | 0.086944 → 0.087012 (+0.079%) | 0.050282 → 0.050252 (−0.058%) | 88.88 → 91.77 | 89.26 → 91.89 / 96.78 → 94.14 | 980.74 → 1238.44 |
| B · Two decodes per frame | `kidnapping_box` | 0.060236 → 0.060098 (−0.230%) | 0.056034 → 0.056000 (−0.061%) | 90.33 → 117.83 | 90.39 → 111.07 / 91.55 → 127.12 | 963.90 → 1232.04 |
| B · Two decodes per frame | `person_tracking` | 0.086944 → 0.084816 (−2.447%) | 0.050282 → 0.050060 (−0.441%) | 91.01 → 120.79 | 91.18 → 120.91 / 95.19 → 124.04 | 980.74 → 1249.49 |
| C · Spatial attention gating | `kidnapping_box` | 0.060236 → 0.060242 (+0.010%) | 0.056034 → 0.056052 (+0.031%) | 82.11 → 93.32 | 81.83 → 90.85 / 83.84 → 102.51 | 963.90 → 966.11 |
| C · Spatial attention gating | `person_tracking` | 0.086944 → 0.088915 (+2.267%) | 0.050282 → 0.050258 (−0.047%) | 83.24 → 83.44 | 82.66 → 83.04 / 84.83 → 87.55 | 980.74 → 981.79 |

## Decision

Each clip had to reduce at least one error by 2% and increase the other by at most 2%.

- A replaced 8/20 and 2/20 second references. Both error changes stayed below 0.1% in magnitude. Peak allocation rose by about 26–27%.
- B accepted all 40 predetermined `t−35` proposals. Mean latency rose about 30–33%. Only `person_tracking` passed the single-window gate. Rejection on real video remains untested.
- C used the official reference IDs and applied a spatially varying bias on all 40 frames. It downweighted 276 and 301 grid entries. On real frames, all-one gating matched official predictions and cache values exactly. Nonuniform gating changed the output. In `person_tracking`, AbsRel increased by 2.27% and depth-change MAE fell by 0.05%.

These conclusions apply to the frozen settings and two selected development windows. The subsequent fixed-interval study tested B's fixed proposal with one decode per frame. [Follow-up results](../second-reference-gap/RESULTS.md)

## Reproduction and verification

| Method | Results and configuration | Verification |
| --- | --- | --- |
| A | [Summary](A/results/summary.json) · [Reproduction](A/README.md) · [Run configuration](A/code/method_config.json) | [Checks](A/verification.json) |
| B | [Summary](B/results/summary.json) · [Launcher](B/launch_b.py) · [Run configuration](B/method_config.json) | [Independent recalculation](B/results/verification.json) |
| C | [Summary](C/c-run/results/summary.json) · [Launcher](C/run_c_pipeline.py) · [Run configuration](C/c-run/method_config.json) | [Recalculation and gating checks](C/c-run/audit_c.json) |

[Method B raw prediction archive](https://github.com/yuqiwang-bit/vda-streaming-depth/releases/tag/reproduction-assets-2026-12-02) · [Archive manifest](B/raw_predictions_manifest.json)
