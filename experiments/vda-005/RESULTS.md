# VDA-005. Post-cut scale drift and a single-reference transition

The main Colab L4 run reused two constructed Bonn cuts and two natural-continuity controls from VDA-004. It compared official retention, full reset, retention of the most recent old frame, and similarity-based selection of one old frame. Both single-reference policies restarted independently at target frame one and used the old frame only in the second reference slot on frames 2–20.

## What the scale diagnostic explained

Under the shared calibration, full reset raised AbsRel on target frames 6–20 by 0.01789 and 0.02265 in the two cut directions. A per-frame affine fit on disjoint checkerboard pixels reduced the mean absolute framewise gap by 93.57% and 90.99%. Freezing the fit from the first five target frames reduced it by 28.34% and 41.14%. This diagnostic uses ground truth and provides evidence of time-varying scale and offset in the outputs. The primary online metrics retain the common calibration.

## Online quality and independent clips

In box → tracking, keeping the last old frame and choosing one by similarity reduced AbsRel relative to full reset by 9.74% and 10.55% on frames 6–20. In tracking → box, both policies increased AbsRel over full reset in that window. Neither policy passed the two-direction gate against full official retention on frames 1–20.

The independently specified `balloon2` and `moving_obstructing_box` clips showed another direction-dependent tradeoff. On the reverse cut the similarity-selected policy reduced frames 6–20 AbsRel by 21.26% relative to keeping the last old frame. Over frames 1–20 it improved AbsRel by 8.57% relative to official retention while increasing temporal error by 2.58%, above the 2% allowance.

The old cache record occupied 8.47 MiB for each single-reference policy. The similarity selector also carried 0.98 MiB of descriptors. The study covers one replacement slot and a 19-frame transition at known cut points.

[Primary quality](evidence/run01/quality.csv) · [Primary resource measurements](evidence/run01/resources.csv) · [Independent-clip quality](evidence/run02/quality.csv) · [Frozen configuration](evidence/transition_config.json) · [Primary verification](evidence/run01/verification.json) · [Independent verification](evidence/run02/verification.json)
