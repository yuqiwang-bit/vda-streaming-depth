# VDA-004. Known scene cuts and layerwise history packing

The study ran four policies on one Colab NVIDIA L4. Two labeled hard cuts were constructed by splicing Bonn tracking and box recordings in both directions. Each target also had a natural-continuity control. The known-cut comparison used shared target calibration across policies, with temporal errors measured within the target shot.

| Cut direction | Official AbsRel | Full-reset AbsRel | Relative increase | Official → full-reset depth-change MAE (m) |
| --- | ---: | ---: | ---: | ---: |
| Tracking → box | 0.04863 | 0.06573 | 35.18% | 0.05534 → 0.06123 |
| Box → tracking | 0.05294 | 0.06324 | 19.45% | 0.06130 → 0.07234 |

The table covers target frames 1–20. Box → tracking briefly improved AbsRel by 33.28% in the first five frames, alongside a 46.57% rise in depth-change MAE. Its AbsRel then increased by 51.73% on frames 6–20. Full reset missed the prespecified quality gate in both directions, so the separate frozen-detector stage did not trigger. The natural-continuity controls showed higher temporal error after a false reset under both calibration variants.

Layerwise packing preserved predictions, ordered reference IDs, and all new layer states exactly for both the retention and reset policies. The full-stream peak comparing reset to reset plus packing fell from 958.23 to 761.88 MiB (20.49%) in each direction. Post-cut timing and peak values were measured in separate replays.

[Quality measurements](evidence/quality.csv) · [Relative changes and calibration sensitivity](evidence/quality_deltas.csv) · [Resource measurements](evidence/resources.csv) · [Frozen configuration](evidence/cut_config.json) · [Verification](evidence/verification.json)
