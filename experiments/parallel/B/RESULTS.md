# B. Two-decode benchmark results

The official streaming VDA-S and B ran on the same Colab Tesla T4. Each clip contributed 20 frames and used a common official-prefix calibration. The frozen proposal was `t−35` on every frame. The maximum prefix prediction difference was zero.

| Bonn development window | AbsRel | Adjacent-frame depth-change MAE (m) | Mean latency (ms) | P50 (ms) | P95 (ms) | Peak PyTorch allocation (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| kidnapping_box | 0.06023616 → 0.06009765 (-0.23%) | 0.05603423 → 0.05600010 (-0.06%) | 90.33 → 117.83 | 90.39 → 111.07 | 91.55 → 127.12 | 963.90 → 1232.04 |
| person_tracking | 0.08694361 → 0.08481591 (-2.45%) | 0.05028172 → 0.05006020 (-0.44%) | 91.01 → 120.79 | 91.18 → 120.91 | 95.19 → 124.04 | 980.74 → 1249.49 |

B accepted all 40 proposals and performed one image encode and two decodes on every evaluated frame. Five synthetic CUDA cases checked the gate's ability to reject candidates. `kidnapping_box` missed the 2% threshold, so B did not pass the joint development criterion.

An independent check read the saved NPZ predictions, paired Bonn depth PNGs, and common calibration. It reproduced both error metrics frame by frame with a maximum discrepancy of zero.

[Reproduction launcher](launch_b.py) · [Verification](results/verification.json) · [Prediction archive](https://github.com/yuqiwang-bit/vda-streaming-depth/releases/tag/reproduction-assets-2026-12-02) · [Archive manifest](raw_predictions_manifest.json)
