# Long-reference replacement results

Both development clips ran on a Colab Tesla T4 using the frozen VDA-S relative-depth weights and input size 518. Each clip started from its official cache snapshot at the first eligible event with stride 3. The table covers the 20 frames after replacement.

| Bonn sequence | Intervention sample | Candidate RGB-D pair index | Long-reference local similarity | Similarity to three recent frames | AbsRel ↓ | Depth-change MAE ↓ (m) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| kidnapping_box | 56 | 42 | 0.782 → 0.872 | 0.933 | 0.060236 → 0.059416 (−1.36%) | 0.056034 → 0.056008 (−0.05%) |
| person_tracking | 113 | 213 | 0.665 → 0.763 | 0.947 | 0.086944 → 0.103644 (+19.21%) | 0.050282 → 0.050887 (+1.20%) |

Parentheses show relative changes from the official branch. Both branches use the same scale and shift fit to the preceding 30 frames. Adjacent-frame depth-change MAE includes the intervention boundary.

The official snapshot replay reproduced the first evaluated prediction exactly in both clips. Each cache kept 42 entries in the same order. The replacement changed the first long reference, with slots 1 and later held fixed.

Both clips missed the 2% threshold for advancing to a full four-group evaluation. AbsRel improved on all 20 frames in `kidnapping_box` and worsened on all 20 frames in `person_tracking`. In the latter, mean absolute deterioration rose from 0.01384 over the first five frames to 0.01765 over the last 15 despite higher local similarity for the selected reference.

Recent-frame similarity exceeded 0.93 at both events. These windows test a long-reference mismatch with relevant recent context. Scene-cut resets require an independent evaluation with actual cuts.

[Paired measurements](results/paired_probe_summary.json) · [Per-frame error curves](results/paired_errors.png) · [Reproduction](README.md)
